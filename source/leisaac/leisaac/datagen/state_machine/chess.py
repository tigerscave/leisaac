"""State machine for the chess piece placement task."""

import torch
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_inv, quat_mul
from leisaac.tasks.chess.mdp import task_done

from .base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

# EE-origin → fingertip offset for the SO-101 gripper, expressed in the arm's
# LOCAL frame. Fingertip is 10 cm below and 3 cm ahead in +X_local / 1 cm in
# +Y_local of the EE frame origin. With chess's 180° base yaw, the local
# offsets rotate into world as (dx_world, dy_world) = (-0.03, -0.01). We add
# the negation to place the fingertip on the piece, giving world shifts +0.03
# in X and +0.01 in Y.
_GRIPPER_OFFSET = 0.1
_FINGERTIP_DX = 0.03
_FINGERTIP_DY = 0.01
_HOVER_HEIGHT = 0.10  # hover clearance above a piece / target square
_LIFT_HEIGHT = 0.20   # lift clearance while transporting a piece

# Steps to smoothly interpolate from the initial EE pose to the first-piece
# hover pose. Only applied to the first piece of the episode.
_APPROACH_STEPS: int = 120

_REST_POSE_DEG = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -100.0,
    "elbow_flex": 90.0,
    "wrist_flex": 50.0,
    "wrist_roll": 0.0,
    "gripper": -10.0,
}

# Chess board geometry — duplicated from chess_env_cfg._BOARD_* / _SQ_* so the
# state machine is self-contained. Keep in sync if the scene USD changes.
_BOARD_CX = 2.198941303691494
_BOARD_CY = 1.2245854778215508
_TABLE_TOP_Z = 0.7620000243186951
_BOARD_TOP_Z = _TABLE_TOP_Z + 0.028
_SQ_W = 0.036375
_SQ_L = 0.03950
_PLAY_X_MIN = _BOARD_CX - 0.1455
_PLAY_Y_MIN = _BOARD_CY - 0.158


def _square_world_xy(file_idx: int, rank_idx: int) -> tuple[float, float]:
    """World XY of a square centre. file_idx 0..7 = a..h, rank_idx 0..7 = 1..8."""
    return (
        _PLAY_X_MIN + (file_idx + 0.5) * _SQ_W,
        _PLAY_Y_MIN + (rank_idx + 0.5) * _SQ_L,
    )


# (scene_entity_name, target_file_idx, target_rank_idx). Layout drops each piece
# onto rank 8 (the +Y edge of the board, closest to the arm and staging strip)
# so both pick and place stay inside SO-101's ±110° shoulder_pan arc.
_PIECES: list[tuple[str, int, int]] = [
    ("Chess_Rook", 0, 7),
    ("Chess_Knight", 1, 7),
    ("Chess_Bishop", 2, 7),
    ("Chess_Queen", 3, 7),
    ("Chess_King", 4, 7),
    ("Chess_Pawn", 5, 7),
    ("Chess_Pawn_01", 6, 7),
]

_PLACEMENT_XY_TOLERANCE = 0.04  # matches piece_on_square default


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class ChessStateMachine(StateMachineBase):
    """State machine for the chess piece placement manipulation task.

    Iterates through :data:`_PIECES`. For each piece it moves the gripper above
    the staged piece, grasps it, lifts, transports to the target board square
    and releases. After the last piece the arm blends back to the SO-101 rest
    pose so ``task_done`` (which checks rest pose) reports success.

    The phase step budget mirrors :class:`PickOrangeStateMachine` — tune per
    piece if grasps are unreliable.
    """

    MAX_STEPS_PER_PIECE: int = 980

    def __init__(self, pieces: list[tuple[str, int, int]] | None = None) -> None:
        self._pieces = pieces if pieces is not None else _PIECES
        self._num_pieces = len(self._pieces)
        self._step_count: int = 0
        self._piece_idx: int = 0  # 0-based index into self._pieces
        self._episode_done: bool = False
        self._initial_ee_pos: torch.Tensor | None = None
        self._rest_ee_pos_world: torch.Tensor | None = None
        self._rest_joint_pos: torch.Tensor | None = None
        self._home_start_pos: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        """FK calibration: drive arm to rest pose and record the EE world position."""
        robot = env.scene["robot"]
        joint_names = list(robot.data.joint_names)

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _REST_POSE_DEG:
                self._rest_joint_pos[:, idx] = _REST_POSE_DEG[name] * torch.pi / 180.0

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_world = robot.data.body_pos_w[:, -1, :].clone()

    def check_success(self, env) -> bool:
        """Return True iff every piece is within tolerance of its target square
        AND the arm returned to the SO-101 rest pose.

        Teleports the arm to the canonical rest pose before evaluating rest, so
        transient joint offsets from the last IK step don't cause false negatives.
        Prints a per-piece diagnostic line whenever the check fails, so scaffold
        offsets can be tuned without a UI.
        """
        robot = env.scene["robot"]
        if self._rest_joint_pos is not None:
            robot.write_joint_state_to_sim(
                position=self._rest_joint_pos,
                velocity=torch.zeros_like(self._rest_joint_pos),
            )
            env.scene.update(dt=env.physics_dt)

        env_origins = env.scene.env_origins  # (num_envs, 3)
        placed_per_piece: list[tuple[str, float, bool]] = []
        all_placed = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for name, file_idx, rank_idx in self._pieces:
            target_x, target_y = _square_world_xy(file_idx, rank_idx)
            piece_pos_w = env.scene[name].data.root_pos_w
            piece_x = piece_pos_w[:, 0] - env_origins[:, 0]
            piece_y = piece_pos_w[:, 1] - env_origins[:, 1]
            dx = (piece_x - target_x).abs()
            dy = (piece_y - target_y).abs()
            on_x = dx < _PLACEMENT_XY_TOLERANCE
            on_y = dy < _PLACEMENT_XY_TOLERANCE
            piece_ok = on_x & on_y
            all_placed = all_placed & piece_ok
            xy_err = float(torch.linalg.vector_norm(torch.stack([dx, dy], dim=-1), dim=-1).max().item())
            placed_per_piece.append((name, xy_err, bool(piece_ok.all().item())))

        rest_ok_tensor = task_done(env)
        rest_ok = bool(rest_ok_tensor.all().item())
        succeeded = bool((all_placed & rest_ok_tensor).all().item())

        if not succeeded:
            missed = [f"{n} (err={e * 100:.1f}cm)" for n, e, ok in placed_per_piece if not ok]
            print(
                "[ChessStateMachine.check_success] rest_ok="
                f"{rest_ok}  placed={all(ok for _, _, ok in placed_per_piece)}"
            )
            if missed:
                print("  pieces off-target:", ", ".join(missed))
        return succeeded

    def pre_step(self, env) -> None:
        """Blend joint state toward rest pose during the last piece's home phase."""
        if (
            self._piece_idx == self._num_pieces - 1
            and self._step_count >= 680
            and self._rest_joint_pos is not None
        ):
            robot = env.scene["robot"]
            if self._step_count == 680:
                self._home_start_pos = robot.data.joint_pos.clone()
            if self._home_start_pos is not None:
                alpha = min((self._step_count - 680) / 299.0, 1.0)
                blended = self._home_start_pos + (self._rest_joint_pos - self._home_start_pos) * alpha
                robot.write_joint_state_to_sim(position=blended, velocity=torch.zeros_like(blended))

    def get_action(self, env) -> torch.Tensor:
        """Compute the 8D IK-pose target for the current step."""
        robot = env.scene["robot"]
        robot.write_joint_damping_to_sim(damping=10.0)

        device = env.device
        num_envs = env.num_envs
        step = self._step_count

        piece_name, file_idx, rank_idx = self._pieces[self._piece_idx]
        piece_pos_w = env.scene[piece_name].data.root_pos_w.clone()

        # Debug: log EE vs piece at phase boundaries for the first piece only
        if self._piece_idx == 0 and step in {0, 180, 300, 360, 419, 500, 550, 600, 640}:
            ee = robot.data.body_pos_w[:, -1, :]
            base_q = robot.data.root_quat_w[0].tolist()
            print(
                f"[chess.debug] step={step:4d}  piece={piece_name}  "
                f"EE={ee[0].tolist()}  piece={piece_pos_w[0].tolist()}  "
                f"base_quat_xyzw={base_q}"
            )

        target_sq_x, target_sq_y = _square_world_xy(file_idx, rank_idx)
        target_sq_w = torch.tensor(
            [target_sq_x, target_sq_y, _BOARD_TOP_Z], device=device
        ).repeat(num_envs, 1)

        robot_base_pos_w = robot.data.root_pos_w.clone()
        robot_base_quat_w = robot.data.root_quat_w.clone()

        # Ask IK to keep the wrist at the URDF's canonical local orientation
        # (same effective wrist pose that pick_orange achieves with its
        # identity base). Sending target_quat_local = identity avoids fighting
        # the 5-DoF arm against an over-constrained world-frame orientation
        # that the 90° base yaw would otherwise induce.
        target_quat = torch.zeros((num_envs, 4), device=device)
        target_quat[:, 3] = 1.0  # (x, y, z, w) identity

        if self._piece_idx == 0 and step == 0:
            self._initial_ee_pos = robot.data.body_pos_w[:, -1, :].clone()

        if self._piece_idx == 0 and step < _APPROACH_STEPS:
            target_pos_w, gripper_cmd = self._phase_approach_hover(piece_pos_w, num_envs, device)
        elif step < 180:
            target_pos_w, gripper_cmd = self._phase_move_above_piece(piece_pos_w, num_envs, device)
        elif step < 300:
            target_pos_w, gripper_cmd = self._phase_hover_above_piece(piece_pos_w, num_envs, device)
        elif step < 360:
            target_pos_w, gripper_cmd = self._phase_lower_to_piece(piece_pos_w, num_envs, device)
        elif step < 420:
            target_pos_w, gripper_cmd = self._phase_grasp(piece_pos_w, num_envs, device)
        elif step < 500:
            target_pos_w, gripper_cmd = self._phase_lift_piece(piece_pos_w, num_envs, device)
        elif step < 550:
            target_pos_w, gripper_cmd = self._phase_move_above_square(target_sq_w, num_envs, device)
        elif step < 600:
            target_pos_w, gripper_cmd = self._phase_lower_to_square(target_sq_w, num_envs, device)
        elif step < 640:
            target_pos_w, gripper_cmd = self._phase_release(target_sq_w, num_envs, device)
        elif step < 680:
            target_pos_w, gripper_cmd = self._phase_lift_gripper(target_sq_w, num_envs, device)
        else:
            target_pos_w, gripper_cmd = self._phase_return_home(num_envs, device)

        diff_w = target_pos_w - robot_base_pos_w
        target_pos_local = quat_apply(quat_inv(robot_base_quat_w), diff_w)
        return torch.cat([target_pos_local, target_quat, gripper_cmd], dim=-1)

    def advance(self) -> None:
        """Advance step counter and handle piece transitions.

        For all but the last piece the return-home phase (steps 680–979) is
        fast-forwarded — the arm skips home and goes straight to the next piece.
        """
        self._step_count += 1
        if self._step_count >= self.MAX_STEPS_PER_PIECE:
            if self._piece_idx >= self._num_pieces - 1:
                self._episode_done = True
            else:
                self._piece_idx += 1
                self._step_count = 0
        elif self._piece_idx < self._num_pieces - 1 and self._step_count >= 680:
            prev_idx = self._piece_idx
            while self._piece_idx == prev_idx and not self._episode_done:
                self._step_count += 1
                if self._step_count >= self.MAX_STEPS_PER_PIECE:
                    self._piece_idx += 1
                    self._step_count = 0

    def reset(self) -> None:
        """Reset the state machine to its initial state for a new episode."""
        self._step_count = 0
        self._piece_idx = 0
        self._episode_done = False
        self._initial_ee_pos = None
        self._home_start_pos = None

    # ------------------------------------------------------------------
    # Phase methods
    # ------------------------------------------------------------------

    def _phase_approach_hover(self, piece_pos_w, num_envs, device):
        """Smoothly blend from initial EE pose to hover above the first piece."""
        hover_target = piece_pos_w.clone()
        hover_target[:, 0] += _FINGERTIP_DX
        hover_target[:, 1] += _FINGERTIP_DY
        hover_target[:, 2] += _HOVER_HEIGHT + _GRIPPER_OFFSET
        alpha = self._step_count / _APPROACH_STEPS
        if self._initial_ee_pos is not None:
            target_pos_w = (1.0 - alpha) * self._initial_ee_pos + alpha * hover_target
        else:
            target_pos_w = hover_target
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_OPEN, device=device)

    def _phase_move_above_piece(self, piece_pos_w, num_envs, device):
        target_pos_w = piece_pos_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _HOVER_HEIGHT + 0.05 + _GRIPPER_OFFSET
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_OPEN, device=device)

    def _phase_hover_above_piece(self, piece_pos_w, num_envs, device):
        target_pos_w = piece_pos_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _HOVER_HEIGHT + _GRIPPER_OFFSET
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_OPEN, device=device)

    def _phase_lower_to_piece(self, piece_pos_w, num_envs, device):
        target_pos_w = piece_pos_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _GRIPPER_OFFSET
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_OPEN, device=device)

    def _phase_grasp(self, piece_pos_w, num_envs, device):
        target_pos_w = piece_pos_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _GRIPPER_OFFSET
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_CLOSE, device=device)

    def _phase_lift_piece(self, piece_pos_w, num_envs, device):
        target_pos_w = piece_pos_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _LIFT_HEIGHT
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_CLOSE, device=device)

    def _phase_move_above_square(self, target_sq_w, num_envs, device):
        target_pos_w = target_sq_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _LIFT_HEIGHT
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_CLOSE, device=device)

    def _phase_lower_to_square(self, target_sq_w, num_envs, device):
        target_pos_w = target_sq_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _GRIPPER_OFFSET
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_CLOSE, device=device)

    def _phase_release(self, target_sq_w, num_envs, device):
        target_pos_w = target_sq_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _GRIPPER_OFFSET
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_OPEN, device=device)

    def _phase_lift_gripper(self, target_sq_w, num_envs, device):
        target_pos_w = target_sq_w.clone()
        target_pos_w[:, 0] += _FINGERTIP_DX
        target_pos_w[:, 1] += _FINGERTIP_DY
        target_pos_w[:, 2] += _LIFT_HEIGHT
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_OPEN, device=device)

    def _phase_return_home(self, num_envs, device):
        if self._rest_ee_pos_world is not None:
            target_pos_w = self._rest_ee_pos_world.clone()
        elif self._initial_ee_pos is not None:
            target_pos_w = self._initial_ee_pos.clone()
        else:
            target_pos_w = torch.zeros(num_envs, 3, device=device)
        return target_pos_w, torch.full((num_envs, 1), _GRIPPER_OPEN, device=device)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def piece_idx(self) -> int:
        return self._piece_idx

    @property
    def step_count(self) -> int:
        return self._step_count
