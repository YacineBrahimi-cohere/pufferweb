// =========================================================================
// CARTPOLE — PufferLib Ocean GPU Environment (4-dim obs, 2 discrete actions)
// =========================================================================
// Edit the constants or reward function below and press Run / Ctrl+S / :w
// to hot-reload on the GPU!
//
// Actions:
//   0 = Push Left (-CARTPOLE_FORCE)    1 = Push Right (+CARTPOLE_FORCE)
//
// EnvState layout:
//   float_0 = cart_position       float_1 = cart_vel
//   float_2 = pole_angle     float_3 = pole_ang_vel
//   float_4 = episode_return int_0   = tick
//   previous_action = action taken on the previous step
// =========================================================================

// --- Quick Tweaks ---
const CARTPOLE_ACTION_LEFT: f32  = 0.0;
const CARTPOLE_ACTION_RIGHT: f32 = 1.0;

const CARTPOLE_GRAVITY: f32      = 9.8;   // Gravity acceleration (m/s^2)
const CARTPOLE_FORCE: f32        = 10.0;  // Horizontal push magnitude (N)
const CARTPOLE_TIMESTEP: f32     = 0.02;  // Integration timestep (50 Hz)
const CARTPOLE_POSITION_LIMIT: f32    = 2.4;   // Track half-width before falling off
const CARTPOLE_ANGLE_DEGREES: f32    = 12.0;  // Max tilt angle (degrees) before termination
const CARTPOLE_MAX_STEPS: i32    = 200;   // Episode horizon (max score)

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn cartpole_compute_reward(
    cart_position: f32,
    pole_angle: f32,
    episode_done: bool,
    action: f32,
    previous_action: f32,
) -> f32 {
    // Base reward: +1 every step the pole stays balanced
    var reward = select(1.0, 0.0, episode_done);
    return reward;
}

// --- Observations (4 raw physical state variables) ---
fn cartpole_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let observation_offset = environment_index * 4u;
    observations[observation_offset + 0u] = (*state).float_0; // cart position
    observations[observation_offset + 1u] = (*state).float_1; // cart velocity
    observations[observation_offset + 2u] = (*state).float_2; // pole angle (rad)
    observations[observation_offset + 3u] = (*state).float_3; // pole angular velocity
}

// --- Reset ---
fn cartpole_reset_state(state: ptr<function, EnvState>) {
    (*state).float_4 = 0.0;     // episode_return
    (*state).previous_action = 0.0; // clear previous action
    // Randomize initial state uniformly in [-0.04, +0.04]
    (*state).random_state = xorshift32((*state).random_state); (*state).float_0 = random_float((*state).random_state) * 0.08 - 0.04;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_1 = random_float((*state).random_state) * 0.08 - 0.04;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_2 = random_float((*state).random_state) * 0.08 - 0.04;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_3 = random_float((*state).random_state) * 0.08 - 0.04;
    (*state).int_0 = 0;         // tick
}

// --- Physics, Rewards & Termination ---
fn cartpole_step_environment(environment_index: u32, state: ptr<function, EnvState>, action: f32) {
    let previous_action = (*state).previous_action;
    let push_force = select(-CARTPOLE_FORCE, CARTPOLE_FORCE, action > 0.5);
    let pole_angle = (*state).float_2;
    let angle_squared = pole_angle * pole_angle;

    // High-precision Taylor cos/sin near upright (WGSL trig allows 2^-11 error)
    let cos_angle = select(
        cos(pole_angle),
        1.0 + angle_squared * (-0.5 + angle_squared * (1.0 / 24.0 - angle_squared / 720.0)),
        abs(pole_angle) <= 0.5,
    );
    let sin_angle = select(
        sin(pole_angle),
        pole_angle * (1.0 + angle_squared * (-1.0 / 6.0 + angle_squared * (1.0 / 120.0 - angle_squared / 5040.0))),
        abs(pole_angle) <= 0.5,
    );

    // Equations of motion (matches Ocean cartpole.h)
    let total_mass = 1.1;
    let pole_mass_length = 1.2;
    let angular_velocity = (*state).float_3;
    let temp_accel = (push_force + pole_mass_length * angular_velocity * angular_velocity * sin_angle) / total_mass;
    let pole_angular_acceleration = (CARTPOLE_GRAVITY * sin_angle - cos_angle * temp_accel) / (0.5 * (4.0 / 3.0 - cos_angle * cos_angle));
    let cart_accel = temp_accel - pole_mass_length * pole_angular_acceleration * cos_angle / total_mass;

    // Semi-implicit Euler step
    (*state).float_0 = (*state).float_0 + CARTPOLE_TIMESTEP * (*state).float_1;
    (*state).float_1 = (*state).float_1 + CARTPOLE_TIMESTEP * cart_accel;
    (*state).float_2 = (*state).float_2 + CARTPOLE_TIMESTEP * (*state).float_3;
    (*state).float_3 = (*state).float_3 + CARTPOLE_TIMESTEP * pole_angular_acceleration;
    (*state).int_0 = (*state).int_0 + 1;

    // Terminate if cart leaves track or pole tilts past CARTPOLE_ANGLE_DEGREES
    let angle_limit_radians = CARTPOLE_ANGLE_DEGREES * 2.0 * PI / 360.0;
    let terminated = (*state).float_0 < -CARTPOLE_POSITION_LIMIT || (*state).float_0 > CARTPOLE_POSITION_LIMIT
        || (*state).float_2 < -angle_limit_radians || (*state).float_2 > angle_limit_radians;
    let truncated = (*state).int_0 >= CARTPOLE_MAX_STEPS;
    let episode_done = terminated || truncated;

    let step_reward = cartpole_compute_reward((*state).float_0, (*state).float_2, episode_done, action, previous_action);
    (*state).float_4 = (*state).float_4 + step_reward;
    (*state).previous_action = action;
    rewards[environment_index] = step_reward;
    terminals[environment_index] = select(0.0, 1.0, terminated);

    if (episode_done) {
        (*state).log_score = (*state).log_score + f32((*state).int_0);
        (*state).log_performance = (*state).log_performance + (*state).float_4 / f32(CARTPOLE_MAX_STEPS);
        (*state).log_length = (*state).log_length + f32((*state).int_0);
        (*state).log_count = (*state).log_count + 1.0;
        cartpole_reset_state(state);
    }
    cartpole_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    cartpole_reset_state(&state);
    cartpole_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    cartpole_step_environment(environment_index, &state, actions[environment_index]);
    environments[environment_index] = state;
}

// --- Self-Contained GPU Renderer (runs only on the 16 visible grid cells) ---
// Normalized canvas: (0,0)=top-left, (1,1)=bottom-right, RGB in [0,1], max 256 primitives.
// Helpers: draw_background, draw_rect, draw_rect_outline, draw_circle, draw_line, draw_bar.
@compute @workgroup_size(16, 1, 1)
fn env_draw(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let view_index = global_id.x;
    if (view_index >= environment_params.batch_size) { return; }
    let state = environments[view_index];
    draw_begin(view_index);
    draw_background(view_index, 0.03, 0.07, 0.09);

    let track_y = 0.72;
    draw_line(view_index, 0.06, track_y, 0.94, track_y, 0.20, 0.46, 0.52);

    let cart_center_x = 0.5 + clamp(state.float_0 / CARTPOLE_POSITION_LIMIT, -1.0, 1.0) * 0.40;
    let pole_length = 0.38;
    let tip_x = cart_center_x + sin(state.float_2) * pole_length;
    let tip_y = track_y - cos(state.float_2) * pole_length;

    draw_rect(view_index, cart_center_x - 0.075, track_y - 0.04, 0.15, 0.08, 0.16, 0.85, 0.88);
    draw_line(view_index, cart_center_x, track_y - 0.02, tip_x, tip_y, 0.98, 0.76, 0.25);
    draw_circle(view_index, tip_x, tip_y, 0.026, 1.0, 0.92, 0.45);
}
