// =========================================================================
// FLAPPY — PufferLib Ocean GPU Environment (6-dim obs, 2 discrete actions)
// =========================================================================
// Edit the constants or reward function below and press Run / Ctrl+S / :w
// to hot-reload on the GPU!
//
// Actions:
//   0 = Glide (gravity only)    1 = Flap (set vertical velocity = FLAPPY_JUMP_VELOCITY_Y)
//
// EnvState layout:
//   float_0 = bird_position_y        float_1 = bird_vel_y
//   float_2/float_3 = pipe 0 (position_x, gap_position_y)
//   float_4/float_5 = pipe 1 (position_x, gap_position_y)
//   float_6/float_7 = pipe 2 (position_x, gap_position_y)
//   int_0 = tick                int_1 = pipes_cleared (score)
//   mask_0 = passed bitmask     previous_action = previous step action
// =========================================================================

// --- Quick Tweaks ---
const FLAPPY_ACTION_GLIDE: f32 = 0.0;
const FLAPPY_ACTION_FLAP: f32  = 1.0;

const FLAPPY_SCREEN_HEIGHT: f32 = 640.0; // Screen height
const FLAPPY_BIRD_POSITION_X: f32    = 96.0;  // Fixed bird horizontal position
const FLAPPY_BIRD_RADIUS: f32   = 14.0;  // Bird collision radius
const FLAPPY_GRAVITY: f32       = 0.45;  // Downward acceleration per step
const FLAPPY_JUMP_VELOCITY_Y: f32    = -7.5;  // Upward impulse on flap
const FLAPPY_PIPE_SPEED: f32    = 3.0;   // Horizontal pipe scroll speed
const FLAPPY_PIPE_WIDTH: f32    = 58.0;  // Pipe column width
const FLAPPY_GAP_HALF: f32      = 95.0;  // Half-height of vertical pipe opening
const FLAPPY_PIPE_SPACING: f32  = 220.0; // Horizontal spacing between pipes
const FLAPPY_MAX_STEPS: i32     = 4096;  // Max ticks per episode

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn flappy_compute_reward(
    pipes_cleared_step: f32,
    bird_position_y: f32,
    next_gap_position_y: f32,
    crashed: bool,
    action: f32,
    previous_action: f32,
) -> f32 {
    // Small survival reward + +1.0 per cleared pipe
    var reward = 0.01 + pipes_cleared_step;
    // Shaping bonus for staying aligned with the upcoming pipe gap center
    let center_error = abs(bird_position_y - next_gap_position_y) / 320.0;
    reward = reward + 0.03 * (1.0 - clamp(center_error, 0.0, 1.0));
    if (crashed) {
        reward = reward - 1.0;
    }
    return reward;
}

// --- Pipe Slot Accessors (3 recycling pipes) ---
fn flappy_get_pipe_position_x(state: ptr<function, EnvState>, pipe_index: i32) -> f32 {
    if (pipe_index == 0) { return (*state).float_2; }
    if (pipe_index == 1) { return (*state).float_4; }
    return (*state).float_6;
}

fn flappy_get_pipe_gap(state: ptr<function, EnvState>, pipe_index: i32) -> f32 {
    if (pipe_index == 0) { return (*state).float_3; }
    if (pipe_index == 1) { return (*state).float_5; }
    return (*state).float_7;
}

fn flappy_set_pipe(state: ptr<function, EnvState>, pipe_index: i32, pipe_position_x: f32, pipe_gap: f32) {
    if (pipe_index == 0) { (*state).float_2 = pipe_position_x; (*state).float_3 = pipe_gap; }
    else if (pipe_index == 1) { (*state).float_4 = pipe_position_x; (*state).float_5 = pipe_gap; }
    else { (*state).float_6 = pipe_position_x; (*state).float_7 = pipe_gap; }
}

// Find the closest and second-closest pipes still ahead of the bird
fn flappy_next_pair(state: ptr<function, EnvState>) -> vec2<i32> {
    var first_index = -1;
    var second_index = -1;
    var first_position_x = 1e9;
    var second_position_x = 1e9;
    for (var pipe_index = 0; pipe_index < 3; pipe_index = pipe_index + 1) {
        let pipe_position_x = flappy_get_pipe_position_x(state, pipe_index);
        if (pipe_position_x + FLAPPY_PIPE_WIDTH - FLAPPY_BIRD_POSITION_X < 0.0) { continue; }
        if (first_index < 0 || pipe_position_x < first_position_x) {
            second_index = first_index;
            second_position_x = first_position_x;
            first_index = pipe_index;
            first_position_x = pipe_position_x;
        } else if (second_index < 0 || pipe_position_x < second_position_x) {
            second_index = pipe_index;
            second_position_x = pipe_position_x;
        }
    }
    if (first_index < 0) { first_index = 0; }
    if (second_index < 0) { second_index = first_index; }
    return vec2<i32>(first_index, second_index);
}

// --- Observations (6 floats: bird position_y/velocity_y + next 2 pipes' dist_x & gap_position_y) ---
fn flappy_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let next_pair = flappy_next_pair(state);
    let first_pipe_position_x = flappy_get_pipe_position_x(state, next_pair.x);
    let first_pipe_gap = flappy_get_pipe_gap(state, next_pair.x);
    let second_pipe_position_x = flappy_get_pipe_position_x(state, next_pair.y);
    let second_pipe_gap = flappy_get_pipe_gap(state, next_pair.y);
    let observation_offset = environment_index * 6u;
    observations[observation_offset + 0u] = (*state).float_0 / FLAPPY_SCREEN_HEIGHT;
    observations[observation_offset + 1u] = (*state).float_1 / 16.0;
    observations[observation_offset + 2u] = (first_pipe_position_x + FLAPPY_PIPE_WIDTH - FLAPPY_BIRD_POSITION_X) / 420.0;
    observations[observation_offset + 3u] = first_pipe_gap / FLAPPY_SCREEN_HEIGHT;
    observations[observation_offset + 4u] = (second_pipe_position_x + FLAPPY_PIPE_WIDTH - FLAPPY_BIRD_POSITION_X) / 420.0;
    observations[observation_offset + 5u] = second_pipe_gap / FLAPPY_SCREEN_HEIGHT;
}

// --- Reset ---
fn flappy_reset_state(state: ptr<function, EnvState>) {
    (*state).float_0 = 320.0;   // bird centered vertically
    (*state).float_1 = 0.0;     // zero vertical velocity
    (*state).int_0 = 0;         // tick
    (*state).int_1 = 0;         // score
    (*state).mask_0 = 0u;       // cleared-pipe mask
    (*state).previous_action = 0.0; // clear previous action
    for (var pipe_index = 0; pipe_index < 3; pipe_index = pipe_index + 1) {
        (*state).random_state = xorshift32((*state).random_state);
        let gap_position_y = 114.0 + random_float((*state).random_state) * 412.0;
        flappy_set_pipe(state, pipe_index, FLAPPY_PIPE_SPACING + f32(pipe_index) * FLAPPY_PIPE_SPACING, gap_position_y);
    }
}

// --- Physics, Pipe Collisions & Rewards ---
fn flappy_step_environment(environment_index: u32, state: ptr<function, EnvState>, action: f32) {
    let previous_action = (*state).previous_action;
    (*state).int_0 = (*state).int_0 + 1;
    var pipes_cleared_step = 0.0;
    var terminal_flag = 0.0;

    // 1. Bird flap & gravity
    if (action > 0.5) {
        (*state).float_1 = FLAPPY_JUMP_VELOCITY_Y;
    }
    (*state).float_1 = (*state).float_1 + FLAPPY_GRAVITY;
    (*state).float_0 = (*state).float_0 + (*state).float_1;

    // Track rightmost pipe so recycled pipes spawn evenly spaced behind it
    var rightmost_position_x = 0.0;
    for (var pipe_index = 0; pipe_index < 3; pipe_index = pipe_index + 1) {
        let pipe_position_x = flappy_get_pipe_position_x(state, pipe_index);
        if (pipe_position_x > rightmost_position_x) { rightmost_position_x = pipe_position_x; }
    }

    // Ceiling / floor crash check
    var episode_done = ((*state).float_0 - FLAPPY_BIRD_RADIUS < 0.0)
        || ((*state).float_0 + FLAPPY_BIRD_RADIUS > FLAPPY_SCREEN_HEIGHT);

    // 2. Scroll pipes, score cleared pipes, check collisions, recycle off-screen pipes
    for (var pipe_index = 0; pipe_index < 3; pipe_index = pipe_index + 1) {
        var pipe_position_x = flappy_get_pipe_position_x(state, pipe_index) - FLAPPY_PIPE_SPEED;
        var pipe_gap = flappy_get_pipe_gap(state, pipe_index);
        let passed_bit = 1u << u32(pipe_index);
        if (((*state).mask_0 & passed_bit) == 0u && pipe_position_x + FLAPPY_PIPE_WIDTH < FLAPPY_BIRD_POSITION_X) {
            (*state).mask_0 = (*state).mask_0 | passed_bit;
            (*state).int_1 = (*state).int_1 + 1;
            pipes_cleared_step = pipes_cleared_step + 1.0;
        }
        let overlap_horizontal = (FLAPPY_BIRD_POSITION_X + FLAPPY_BIRD_RADIUS > pipe_position_x)
            && (FLAPPY_BIRD_POSITION_X - FLAPPY_BIRD_RADIUS < pipe_position_x + FLAPPY_PIPE_WIDTH);
        let outside_gap = ((*state).float_0 - FLAPPY_BIRD_RADIUS < pipe_gap - FLAPPY_GAP_HALF)
            || ((*state).float_0 + FLAPPY_BIRD_RADIUS > pipe_gap + FLAPPY_GAP_HALF);
        if (overlap_horizontal && outside_gap) {
            episode_done = true;
        }
        if (pipe_position_x + FLAPPY_PIPE_WIDTH < 0.0) {
            (*state).random_state = xorshift32((*state).random_state);
            pipe_position_x = rightmost_position_x + FLAPPY_PIPE_SPACING;
            pipe_gap = 114.0 + random_float((*state).random_state) * 412.0;
            (*state).mask_0 = (*state).mask_0 & (~passed_bit);
            rightmost_position_x = pipe_position_x;
        }
        flappy_set_pipe(state, pipe_index, pipe_position_x, pipe_gap);
    }

    let next_pair = flappy_next_pair(state);
    let next_gap_position_y = flappy_get_pipe_gap(state, next_pair.x);

    if ((*state).int_0 >= FLAPPY_MAX_STEPS) {
        episode_done = true;
    }

    let step_reward = flappy_compute_reward(
        pipes_cleared_step,
        (*state).float_0,
        next_gap_position_y,
        episode_done,
        action,
        previous_action,
    );
    (*state).previous_action = action;

    // 3. Episode logging & reset
    if (episode_done) {
        terminal_flag = 1.0;
        (*state).log_performance = (*state).log_performance + clamp(f32((*state).int_1) / 20.0, 0.0, 1.0);
        (*state).log_score = (*state).log_score + f32((*state).int_1);
        (*state).log_length = (*state).log_length + f32((*state).int_0);
        (*state).log_count = (*state).log_count + 1.0;
        flappy_reset_state(state);
    }
    rewards[environment_index] = step_reward;
    terminals[environment_index] = terminal_flag;
    flappy_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    flappy_reset_state(&state);
    flappy_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    flappy_step_environment(environment_index, &state, actions[environment_index]);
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
    draw_background(view_index, 0.04, 0.09, 0.13);

    let screen_width = 480.0;
    let inverse_width = 1.0 / screen_width;
    let inverse_height = 1.0 / FLAPPY_SCREEN_HEIGHT;
    let pipe_normalized_width = FLAPPY_PIPE_WIDTH * inverse_width;

    // 3 recycling pipes
    for (var pipe_index = 0; pipe_index < 3; pipe_index = pipe_index + 1) {
        var pipe_position_x = state.float_6;
        var gap_position_y = state.float_7;
        if (pipe_index == 0) { pipe_position_x = state.float_2; gap_position_y = state.float_3; }
        else if (pipe_index == 1) { pipe_position_x = state.float_4; gap_position_y = state.float_5; }
        let left_x = pipe_position_x * inverse_width;
        if (left_x + pipe_normalized_width < 0.0 || left_x > 1.0) { continue; }
        let gap_top = (gap_position_y - FLAPPY_GAP_HALF) * inverse_height;
        let gap_bottom = (gap_position_y + FLAPPY_GAP_HALF) * inverse_height;
        if (gap_top > 0.0) {
            draw_rect(view_index, left_x, 0.0, pipe_normalized_width, gap_top, 0.20, 0.78, 0.44);
        }
        if (gap_bottom < 1.0) {
            draw_rect(view_index, left_x, gap_bottom, pipe_normalized_width, 1.0 - gap_bottom, 0.20, 0.78, 0.44);
        }
    }

    // Bird
    let bird_x = FLAPPY_BIRD_POSITION_X * inverse_width;
    let bird_y = state.float_0 * inverse_height;
    draw_circle(view_index, bird_x, bird_y, 0.032, 1.0, 0.86, 0.22);
    draw_circle(view_index, bird_x + 0.015, bird_y - 0.008, 0.009, 0.05, 0.08, 0.10);
}
