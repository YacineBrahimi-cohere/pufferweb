// =========================================================================
// DOCKING — PufferLib Ocean GPU Environment (8-dim obs, 5 discrete actions)
// =========================================================================
// Pilot a spacecraft into the docking bay softly and aligned horizontally!
// Edit constants or reward below and press Run / Ctrl+S / :w to hot-reload.
//
// Actions:
//   0 = Coast   1 = Turn Left   2 = Turn Right   3 = Thrust   4 = Brake
//
// EnvState layout:
//   float_0 = ship_pos_x      float_1 = ship_pos_y
//   float_2 = heading_rad     float_3 = ship_speed
//   float_4 = dock_pos_x      float_5 = dock_pos_y
//   float_6 = prev_distance   float_7 = episode_return
//   int_0   = tick            int_1   = last_action_int
//   previous_action = action taken on the previous step
// =========================================================================

// --- Quick Tweaks ---
const DOCKING_ACTION_COAST: f32      = 0.0;
const DOCKING_ACTION_TURN_LEFT: f32  = 1.0;
const DOCKING_ACTION_TURN_RIGHT: f32 = 2.0;
const DOCKING_ACTION_THRUST: f32     = 3.0;
const DOCKING_ACTION_BRAKE: f32      = 4.0;

const DOCKING_ARENA_WIDTH: f32  = 256.0; // Space arena width
const DOCKING_ARENA_HEIGHT: f32 = 192.0; // Space arena height
const DOCKING_TURN_RATE: f32    = 0.10;  // Turning rate (rad/step)
const DOCKING_THRUST: f32       = 0.55;  // Forward thrust acceleration
const DOCKING_MAX_SPEED: f32    = 6.0;   // Top ship speed
const DOCKING_DRAG: f32         = 0.92;  // Velocity damping per step
const DOCKING_BAY_RADIUS: f32   = 18.0;  // Base docking bay radius
const DOCKING_MAX_STEPS: i32    = 1024;  // Max ticks before timeout (-0.25)

// Outcome codes passed into docking_compute_reward
const DOCKING_OUTCOME_STEP: i32    = 0; // Normal flight step
const DOCKING_OUTCOME_SUCCESS: i32 = 1; // Soft aligned dock (+1.0)
const DOCKING_OUTCOME_CRASH: i32   = 2; // Wall or bay crash (-1.0)
const DOCKING_OUTCOME_DEFLECT: i32 = 3; // Bay rim bounce (-0.10 extra)
const DOCKING_OUTCOME_TIMEOUT: i32 = 4; // Episode time cap (-0.25)

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn docking_compute_reward(
    distance_progress: f32,
    outcome_code: i32,
    action: f32,
    previous_action: f32,
) -> f32 {
    if (outcome_code == DOCKING_OUTCOME_SUCCESS) { return 1.0; }
    if (outcome_code == DOCKING_OUTCOME_CRASH)   { return -1.0; }
    if (outcome_code == DOCKING_OUTCOME_TIMEOUT) { return -0.25; }

    var reward = clamp(-0.01 + 0.25 * distance_progress, -1.0, 1.0);
    if (outcome_code == DOCKING_OUTCOME_DEFLECT) {
        reward = clamp(reward - 0.10, -1.0, 1.0);
    }
    return reward;
}

// --- Angle Helpers ---
fn docking_wrap_angle(angle_radians: f32) -> f32 {
    let two_pi = 2.0 * PI;
    var wrapped = angle_radians;
    for (var iter = 0; iter < 8; iter = iter + 1) {
        if (wrapped < 0.0) { wrapped = wrapped + two_pi; }
        else if (wrapped >= two_pi) { wrapped = wrapped - two_pi; }
        else { break; }
    }
    return wrapped;
}

fn docking_angle_error(angle_a: f32, angle_b: f32) -> f32 {
    let angle_diff = abs(docking_wrap_angle(angle_a) - docking_wrap_angle(angle_b));
    return min(angle_diff, 2.0 * PI - angle_diff);
}

// --- Observations (8 floats: relative dock position, ship heading, target heading, speed, distance) ---
fn docking_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let delta_x = (*state).float_4 - (*state).float_0;
    let delta_y = (*state).float_5 - (*state).float_1;
    let distance = sqrt(delta_x * delta_x + delta_y * delta_y);
    let observation_offset = environment_index * 8u;
    observations[observation_offset + 0u] = delta_x / DOCKING_ARENA_WIDTH;
    observations[observation_offset + 1u] = delta_y / DOCKING_ARENA_HEIGHT;
    observations[observation_offset + 2u] = cos((*state).float_2);
    observations[observation_offset + 3u] = sin((*state).float_2);
    observations[observation_offset + 4u] = 1.0; // cos(0): target bay faces right (0 rad)
    observations[observation_offset + 5u] = 0.0; // sin(0)
    observations[observation_offset + 6u] = (*state).float_3 / DOCKING_MAX_SPEED;
    observations[observation_offset + 7u] = distance / 320.0;
}

// --- Reset ---
fn docking_reset_state(state: ptr<function, EnvState>) {
    (*state).int_0 = 0;
    (*state).int_1 = 0;
    (*state).float_7 = 0.0;
    (*state).previous_action = 0.0;
    // Spawn ship on left side, dock bay on right side
    (*state).random_state = xorshift32((*state).random_state); (*state).float_0 = DOCKING_ARENA_WIDTH * (0.10 + 0.20 * random_float((*state).random_state));
    (*state).random_state = xorshift32((*state).random_state); (*state).float_1 = DOCKING_ARENA_HEIGHT * (0.20 + 0.60 * random_float((*state).random_state));
    (*state).random_state = xorshift32((*state).random_state); (*state).float_2 = docking_wrap_angle((-0.35 + 0.70 * random_float((*state).random_state)) * PI);
    (*state).float_3 = 0.0;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_4 = DOCKING_ARENA_WIDTH * (0.65 + 0.20 * random_float((*state).random_state));
    (*state).random_state = xorshift32((*state).random_state); (*state).float_5 = DOCKING_ARENA_HEIGHT * (0.20 + 0.60 * random_float((*state).random_state));
    let delta_x = (*state).float_4 - (*state).float_0;
    let delta_y = (*state).float_5 - (*state).float_1;
    (*state).float_6 = sqrt(delta_x * delta_x + delta_y * delta_y);
}

fn docking_finish_episode(environment_index: u32, state: ptr<function, EnvState>, final_reward: f32, success_flag: f32) {
    rewards[environment_index] = final_reward;
    terminals[environment_index] = 1.0;
    (*state).float_7 = (*state).float_7 + final_reward;
    (*state).log_performance = (*state).log_performance + success_flag;
    (*state).log_score = (*state).log_score + final_reward;
    (*state).log_length = (*state).log_length + f32((*state).int_0);
    (*state).log_count = (*state).log_count + 1.0;
    docking_reset_state(state);
    docking_write_observations(environment_index, state);
}

// --- Physics, Wall Bounce & Docking Approach ---
fn docking_step_environment(environment_index: u32, state: ptr<function, EnvState>, action: f32) {
    let previous_action = (*state).previous_action;
    (*state).int_0 = (*state).int_0 + 1;
    let action_code = i32(action + 0.5);
    (*state).int_1 = action_code;

    // 1. Steering & thrust
    if (action_code == 1) { (*state).float_2 = (*state).float_2 - DOCKING_TURN_RATE; }
    else if (action_code == 2) { (*state).float_2 = (*state).float_2 + DOCKING_TURN_RATE; }
    (*state).float_2 = docking_wrap_angle((*state).float_2);

    if (action_code == 3) { (*state).float_3 = (*state).float_3 + DOCKING_THRUST; }
    else if (action_code == 4) { (*state).float_3 = (*state).float_3 - 2.2 * DOCKING_THRUST; }
    (*state).float_3 = clamp((*state).float_3, 0.0, DOCKING_MAX_SPEED) * DOCKING_DRAG;

    (*state).float_0 = (*state).float_0 + (*state).float_3 * cos((*state).float_2);
    (*state).float_1 = (*state).float_1 + (*state).float_3 * sin((*state).float_2);

    // 2. Arena wall collision (high speed = crash -1.0, low speed = bounce)
    var hit_wall_x = false;
    var hit_wall_y = false;
    if ((*state).float_0 < 0.0) { (*state).float_0 = 0.0; hit_wall_x = true; }
    else if ((*state).float_0 > DOCKING_ARENA_WIDTH) { (*state).float_0 = DOCKING_ARENA_WIDTH; hit_wall_x = true; }
    if ((*state).float_1 < 0.0) { (*state).float_1 = 0.0; hit_wall_y = true; }
    else if ((*state).float_1 > DOCKING_ARENA_HEIGHT) { (*state).float_1 = DOCKING_ARENA_HEIGHT; hit_wall_y = true; }

    if (hit_wall_x || hit_wall_y) {
        if ((*state).float_3 > 0.55 * DOCKING_MAX_SPEED) {
            let crash_reward = docking_compute_reward(0.0, DOCKING_OUTCOME_CRASH, action, previous_action);
            docking_finish_episode(environment_index, state, crash_reward, 0.0);
            return;
        }
        if (hit_wall_x) { (*state).float_2 = PI - (*state).float_2; }
        if (hit_wall_y) { (*state).float_2 = -(*state).float_2; }
        (*state).float_2 = docking_wrap_angle((*state).float_2);
        (*state).float_3 = (*state).float_3 * 0.32;
    }

    // 3. Distance-progress shaping reward
    let delta_x = (*state).float_4 - (*state).float_0;
    let delta_y = (*state).float_5 - (*state).float_1;
    let distance = sqrt(delta_x * delta_x + delta_y * delta_y);
    let distance_progress = ((*state).float_6 - distance) / 320.0;
    (*state).float_6 = distance;

    let step_reward = docking_compute_reward(distance_progress, DOCKING_OUTCOME_STEP, action, previous_action);
    (*state).previous_action = action;
    rewards[environment_index] = step_reward;
    terminals[environment_index] = 0.0;
    (*state).float_7 = (*state).float_7 + step_reward;

    // 4. Docking bay approach, soft capture, deflection, or crash
    let heading_error = docking_angle_error((*state).float_2, 0.0);
    let bay_depth = DOCKING_BAY_RADIUS * 1.75;
    let entry_position_x = (*state).float_4 - bay_depth * 0.50;
    let entry_position_y = (*state).float_5;
    var offset_entry_position_x = (*state).float_0 - entry_position_x;
    var offset_entry_position_y = (*state).float_1 - entry_position_y;
    let distance_to_entry = sqrt(offset_entry_position_x * offset_entry_position_x + offset_entry_position_y * offset_entry_position_y);

    let success_radius = DOCKING_BAY_RADIUS * 1.40;
    let soft_radius = DOCKING_BAY_RADIUS * 1.60;
    let crash_radius = DOCKING_BAY_RADIUS * 1.01;

    if (distance_to_entry <= soft_radius) {
        let can_dock = (heading_error <= 0.28 + 0.12) && ((*state).float_3 <= 2.0 * 0.72);
        let soft_approach = ((*state).float_3 <= 2.6 * 0.72) && (heading_error <= 0.28 + 0.35);
        if (distance_to_entry <= success_radius && can_dock) {
            (*state).float_0 = entry_position_x;
            (*state).float_1 = entry_position_y;
            (*state).float_3 = 0.0;
            (*state).float_2 = 0.0;
            let dock_reward = docking_compute_reward(distance_progress, DOCKING_OUTCOME_SUCCESS, action, previous_action);
            docking_finish_episode(environment_index, state, dock_reward, 1.0);
        } else if (distance_to_entry <= crash_radius) {
            let crash_reward = docking_compute_reward(distance_progress, DOCKING_OUTCOME_CRASH, action, previous_action);
            docking_finish_episode(environment_index, state, crash_reward, 0.0);
        } else if (soft_approach) {
            (*state).float_3 = (*state).float_3 * 0.35;
            let new_delta_x = (*state).float_4 - (*state).float_0;
            let new_delta_y = (*state).float_5 - (*state).float_1;
            (*state).float_6 = sqrt(new_delta_x * new_delta_x + new_delta_y * new_delta_y);
            docking_write_observations(environment_index, state);
        } else {
            var inverse_distance = 1.0;
            if (distance_to_entry <= 1e-5) { offset_entry_position_x = -1.0; offset_entry_position_y = 0.0; inverse_distance = 1.0; }
            else { inverse_distance = 1.0 / distance_to_entry; }
            (*state).float_0 = entry_position_x + offset_entry_position_x * inverse_distance * (soft_radius + 1.5);
            (*state).float_1 = entry_position_y + offset_entry_position_y * inverse_distance * (soft_radius + 1.5);
            (*state).float_3 = (*state).float_3 * 0.25;
            let deflect_reward = docking_compute_reward(distance_progress, DOCKING_OUTCOME_DEFLECT, action, previous_action);
            rewards[environment_index] = deflect_reward;
            (*state).float_7 = (*state).float_7 + (deflect_reward - step_reward);
            let new_delta_x = (*state).float_4 - (*state).float_0;
            let new_delta_y = (*state).float_5 - (*state).float_1;
            (*state).float_6 = sqrt(new_delta_x * new_delta_x + new_delta_y * new_delta_y);
            docking_write_observations(environment_index, state);
        }
        return;
    }

    if ((*state).int_0 >= DOCKING_MAX_STEPS) {
        let timeout_reward = docking_compute_reward(distance_progress, DOCKING_OUTCOME_TIMEOUT, action, previous_action);
        docking_finish_episode(environment_index, state, timeout_reward, 0.0);
        return;
    }
    docking_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    docking_reset_state(&state);
    docking_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    docking_step_environment(environment_index, &state, actions[environment_index]);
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
    draw_background(view_index, 0.02, 0.04, 0.08);

    let inverse_width = 1.0 / DOCKING_ARENA_WIDTH;
    let inverse_height = 1.0 / DOCKING_ARENA_HEIGHT;

    // Docking bay target
    let bay_x = state.float_4 * inverse_width;
    let bay_y = state.float_5 * inverse_height;
    let bay_half_width = DOCKING_BAY_RADIUS * inverse_width;
    let bay_half_height = DOCKING_BAY_RADIUS * inverse_height;
    draw_rect_outline(view_index, bay_x - bay_half_width, bay_y - bay_half_height, bay_half_width * 2.0, bay_half_height * 2.0, 0.25, 0.92, 0.55);
    draw_line(view_index, bay_x - bay_half_width * 1.4, bay_y, bay_x - bay_half_width, bay_y, 0.25, 0.92, 0.55);

    // Spacecraft + heading nose
    let ship_x = state.float_0 * inverse_width;
    let ship_y = state.float_1 * inverse_height;
    let nose_x = ship_x + cos(state.float_2) * 0.055;
    let nose_y = ship_y + sin(state.float_2) * 0.055;
    draw_circle(view_index, ship_x, ship_y, 0.028, 0.20, 0.88, 0.95);
    draw_line(view_index, ship_x, ship_y, nose_x, nose_y, 1.0, 0.82, 0.28);
}
