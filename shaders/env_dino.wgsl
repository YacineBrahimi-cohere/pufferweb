// =========================================================================
// DINO — PufferLib Ocean GPU Environment (32-dim obs, 3 discrete actions)
// =========================================================================
// Chrome Dino endless runner! Jump over cacti and duck under low birds.
// Edit constants or reward below and press Run / Ctrl+S / :w to hot-reload!
//
// Actions:
//   0 = Run / Fast-Fall    1 = Jump (when on ground)    2 = Crouch (low hitbox)
//
// EnvState layout:
//   float_0 = dino_position_y     float_1 = dino_velocity_y
//   float_2 = hitbox_width        float_3 = hitbox_height   float_4 = crouch_offset_x
//   int_0   = ticks               int_1   = scroll_speed    int_2   = spawn_interval
//   int_3   = spawn_ticks         int_4   = obstacle_count
//   mask_0  = obstacle type bitmask (bit index: 1 = BIRD, 0 = CACTUS)
//   extra_floats[0..8] = obstacle X positions (up to 9 active obstacles)
//   previous_action = action taken on the previous step
// =========================================================================

// --- Quick Tweaks ---
const DINO_ACTION_RUN: f32      = 0.0;
const DINO_ACTION_JUMP: f32     = 1.0;
const DINO_ACTION_CROUCH: f32   = 2.0;

const DINO_JUMP_VELOCITY_Y: f32 = 10.0;  // Upward jump velocity
const DINO_GRAVITY: f32         = 0.5;   // Downward gravity per tick
const DINO_START_SPEED: i32     = 6;     // Initial scroll speed (pixels/tick)
const DINO_MAX_SPEED: i32       = 15;    // Max scroll speed after speedups
const DINO_STEP_REWARD: f32     = 0.01;  // Survival reward per tick
const DINO_MAX_TICKS: i32       = 10000; // Episode time cap

// --- Reward Function ---
fn dino_compute_reward(
    hit_obstacle: bool,
    is_jumping: bool,
    is_crouching: bool,
    dino_position_y: f32,
    action: f32,
    previous_action: f32,
) -> f32 {
    var reward = DINO_STEP_REWARD;
    if (hit_obstacle) {
        reward = reward - 1.0;
    }
    return reward;
}

// --- Reset ---
fn dino_reset_state(state: ptr<function, EnvState>) {
    (*state).float_0 = 0.0;            // position_y (0 = ground)
    (*state).float_1 = 0.0;            // velocity_y
    (*state).float_2 = 32.0;           // standing width
    (*state).float_3 = 48.0;           // standing height
    (*state).float_4 = 0.0;            // duck offset_x
    (*state).int_0 = 0;                // ticks survived
    (*state).int_1 = DINO_START_SPEED; // scroll speed
    (*state).int_2 = 1;                // spawn_interval countdown
    (*state).int_3 = 0;                // spawn_ticks
    (*state).int_4 = 0;                // active obstacle count
    (*state).mask_0 = 0u;              // obstacle type mask
    (*state).previous_action = 0.0;        // clear previous action
    for (var slot_index = 0u; slot_index < 9u; slot_index = slot_index + 1u) {
        (*state).extra_floats[slot_index] = 0.0;
    }
}

// --- Observations (32 floats: 5 dino stats + 9 obstacle slots x 3 features) ---
fn dino_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let observation_offset = environment_index * 32u;
    observations[observation_offset + 0u] = (*state).float_0 / 100.0;
    observations[observation_offset + 1u] = (*state).float_2 / 64.0;
    observations[observation_offset + 2u] = (*state).float_3 / 48.0;
    observations[observation_offset + 3u] = f32((*state).int_1) / 10.0;
    observations[observation_offset + 4u] = f32((*state).int_0) / 100.0;
    let obstacle_count = u32(max(0, (*state).int_4));
    for (var observation_index = 0u; observation_index < 9u; observation_index = observation_index + 1u) {
        let slot_offset = observation_offset + 5u + observation_index * 3u;
        if (observation_index < obstacle_count) {
            let is_bird = ((*state).mask_0 & (1u << observation_index)) != 0u;
            observations[slot_offset + 0u] = select(0.0, 1.0, is_bird);              // 0=cactus, 1=bird
            observations[slot_offset + 1u] = ((*state).extra_floats[observation_index] - 64.0) / 800.0; // horiz distance
            observations[slot_offset + 2u] = select(0.0, 44.0 / 200.0, is_bird);     // height off ground
        } else {
            observations[slot_offset + 0u] = -1.0;
            observations[slot_offset + 1u] = 0.0;
            observations[slot_offset + 2u] = 0.0;
        }
    }
}

// --- Physics, Obstacle Collisions & Spawning ---
fn dino_step_environment(environment_index: u32, state: ptr<function, EnvState>, action: f32) {
    let previous_action = (*state).previous_action;
    let action_code = i32(action);
    (*state).int_0 = (*state).int_0 + 1;
    (*state).int_3 = (*state).int_3 + 1;
    var hit_obstacle = false;
    var terminal_flag = 0.0;

    // 1. Controls (0=stand/fast-fall, 1=jump from ground, 2=duck)
    if (action_code == 0) {
        (*state).float_1 = -DINO_JUMP_VELOCITY_Y;
        (*state).float_3 = 48.0;
        (*state).float_2 = 32.0;
        (*state).float_4 = 0.0;
    } else if (action_code == 2) {
        (*state).float_1 = -DINO_JUMP_VELOCITY_Y;
        (*state).float_3 = 24.0;
        (*state).float_2 = 64.0;
        (*state).float_4 = 32.0;
    } else if (action_code == 1) {
        if ((*state).float_0 == 0.0) { (*state).float_1 = DINO_JUMP_VELOCITY_Y; }
        (*state).float_3 = 48.0;
        (*state).float_2 = 32.0;
        (*state).float_4 = 0.0;
    }

    // 2. Gravity & ground clamp
    (*state).float_1 = (*state).float_1 - DINO_GRAVITY;
    (*state).float_0 = (*state).float_0 + (*state).float_1;
    if ((*state).float_0 <= 0.0) {
        (*state).float_0 = 0.0;
        (*state).float_1 = 0.0;
    }

    let dino_position_y = (*state).float_0;
    let is_jumping = dino_position_y > 0.0;
    let is_crouching = (action_code == 2);

    // 3. Scroll obstacles & check AABB collisions against Dino
    let dino_max_x = 64.0 + (*state).float_4;
    let dino_min_x = dino_max_x - (*state).float_2;
    let dino_min_y = (*state).float_0;
    let dino_max_y = dino_min_y + (*state).float_3;
    var obstacle_index = 0;
    while (obstacle_index < (*state).int_4) {
        let obstacle_slot = u32(obstacle_index);
        (*state).extra_floats[obstacle_slot] = (*state).extra_floats[obstacle_slot] - f32((*state).int_1);
        let is_bird = ((*state).mask_0 & (1u << obstacle_slot)) != 0u;
        let obstacle_width = select(24.0, 48.0, is_bird);
        let obstacle_position_y = select(0.0, 44.0, is_bird);
        let obstacle_max_x = (*state).extra_floats[obstacle_slot];
        let obstacle_min_x = obstacle_max_x - obstacle_width;
        let obstacle_min_y = obstacle_position_y;
        let obstacle_max_y = obstacle_position_y + 24.0;

        if (dino_min_x <= obstacle_max_x && dino_max_x >= obstacle_min_x && dino_min_y <= obstacle_max_y && dino_max_y >= obstacle_min_y) {
            terminal_flag = 1.0;
            hit_obstacle = true;
            let episode_score = f32((*state).int_0) / 100.0 - 1.0;
            (*state).log_score = (*state).log_score + episode_score;
            (*state).log_performance = (*state).log_performance + episode_score;
            (*state).log_length = (*state).log_length + f32((*state).int_0);
            (*state).log_count = (*state).log_count + 1.0;
            dino_reset_state(state);
            break;
        }
        // Despawn obstacles once scrolled off the left edge
        if ((*state).extra_floats[obstacle_slot] < -obstacle_width) {
            let last_index = (*state).int_4 - 1;
            for (var shift_index = obstacle_index; shift_index < last_index; shift_index = shift_index + 1) {
                (*state).extra_floats[u32(shift_index)] = (*state).extra_floats[u32(shift_index + 1)];
            }
            let lower_mask = (1u << obstacle_slot) - 1u;
            (*state).mask_0 = ((*state).mask_0 & lower_mask) | (((*state).mask_0 >> 1u) & (~lower_mask));
            (*state).int_4 = (*state).int_4 - 1;
        } else {
            obstacle_index = obstacle_index + 1;
        }
    }

    if ((*state).int_0 >= DINO_MAX_TICKS) {
        terminal_flag = 1.0;
        let episode_score = f32((*state).int_0) / 100.0 - 1.0;
        (*state).log_score = (*state).log_score + episode_score;
        (*state).log_performance = (*state).log_performance + episode_score;
        (*state).log_length = (*state).log_length + f32((*state).int_0);
        (*state).log_count = (*state).log_count + 1.0;
        dino_reset_state(state);
    }

    // 4. Spawn 1-3 cacti or a flying bird at speed-scaled intervals
    if ((*state).int_2 > 0 && ((*state).int_3 % (*state).int_2 == 0)) {
        (*state).random_state = xorshift32((*state).random_state);
        var spawn_roll = i32((*state).random_state % 4u) + 1;
        if (spawn_roll < 4) {
            let free_slots = 9 - (*state).int_4;
            if (spawn_roll > free_slots) { spawn_roll = free_slots; }
            for (var cactus_index = 0; cactus_index < spawn_roll; cactus_index = cactus_index + 1) {
                let target_slot = u32((*state).int_4);
                (*state).extra_floats[target_slot] = 800.0 + f32(cactus_index) * 34.0;
                (*state).mask_0 = (*state).mask_0 & ~(1u << target_slot);
                (*state).int_4 = (*state).int_4 + 1;
            }
        } else if ((*state).int_4 < 9) {
            let target_slot = u32((*state).int_4);
            (*state).extra_floats[target_slot] = 858.0; // 800 + 48 + 10
            (*state).mask_0 = (*state).mask_0 | (1u << target_slot);
            (*state).int_4 = (*state).int_4 + 1;
        }
        (*state).random_state = xorshift32((*state).random_state);
        let raw_interval = i32((*state).random_state % 20u) + 45;
        var scaled_interval = i32(f32(raw_interval) / (f32((*state).int_1) / 6.0));
        if (scaled_interval < 1) { scaled_interval = 1; }
        (*state).int_2 = scaled_interval;
        (*state).int_3 = 0;
    }

    // 5. Gradually ramp scroll speed every 600 ticks
    if ((*state).int_0 > 0 && ((*state).int_0 % 600 == 0)) {
        if ((*state).int_1 < DINO_MAX_SPEED) { (*state).int_1 = (*state).int_1 + 1; }
    }

    let step_reward = dino_compute_reward(
        hit_obstacle,
        is_jumping,
        is_crouching,
        dino_position_y,
        action,
        previous_action,
    );
    if (terminal_flag == 0.0) {
        (*state).previous_action = action;
    }
    rewards[environment_index] = step_reward;
    terminals[environment_index] = terminal_flag;
    dino_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    dino_reset_state(&state);
    dino_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    dino_step_environment(environment_index, &state, actions[environment_index]);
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

    let world_width = 800.0;
    let world_height = 400.0;
    let ground_normalized_y = (world_height - 56.0) / world_height;

    draw_background(view_index, 0.055, 0.086, 0.102);
    draw_rect(view_index, 0.0, ground_normalized_y, 1.0, 1.0 - ground_normalized_y, 0.11, 0.165, 0.18);
    draw_line(view_index, 0.0, ground_normalized_y, 1.0, ground_normalized_y, 0.0, 0.67, 0.63);

    // Dino character (standing = green, crouching = teal)
    let dino_right_x = (64.0 + state.float_4) / world_width;
    let dino_width = state.float_2 / world_width;
    let dino_height = state.float_3 / world_height;
    let dino_left_x = dino_right_x - dino_width;
    let dino_bottom_y = ground_normalized_y - state.float_0 / world_height;
    let dino_top_y = dino_bottom_y - dino_height;
    let is_crouching = state.float_3 < 36.0;
    let dino_red = select(0.37, 0.33, is_crouching);
    let dino_green = select(0.96, 0.88, is_crouching);
    let dino_blue = select(0.57, 0.82, is_crouching);
    draw_rect(view_index, dino_left_x, dino_top_y, dino_width, dino_height, dino_red, dino_green, dino_blue);
    draw_circle(view_index, dino_right_x - 0.009, dino_top_y + 0.02, 0.009, 0.04, 0.07, 0.08);

    // Cacti (coral red) and flying birds (amber gold)
    let obstacle_total = clamp(state.int_4, 0, 9);
    for (var obstacle_index = 0; obstacle_index < obstacle_total; obstacle_index = obstacle_index + 1) {
        let slot = u32(obstacle_index);
        let is_bird = (state.mask_0 & (1u << slot)) != 0u;
        let obstacle_width = select(24.0, 48.0, is_bird) / world_width;
        let obstacle_height = 24.0 / world_height;
        let obstacle_right_x = state.extra_floats[slot] / world_width;
        let obstacle_left_x = obstacle_right_x - obstacle_width;
        let obstacle_bottom_y = ground_normalized_y - select(0.0, 44.0, is_bird) / world_height;
        let obstacle_top_y = obstacle_bottom_y - obstacle_height;
        if (obstacle_right_x < 0.0 || obstacle_left_x > 1.0) { continue; }
        let clipped_left = max(0.0, obstacle_left_x);
        let clipped_right = min(1.0, obstacle_right_x);
        if (is_bird) {
            draw_rect(view_index, clipped_left, obstacle_top_y + 0.01, clipped_right - clipped_left, obstacle_height - 0.02, 1.0, 0.65, 0.27);
            draw_line(view_index, clipped_left, obstacle_top_y + 0.01, (clipped_left + clipped_right) * 0.5, obstacle_top_y - 0.02, 1.0, 0.84, 0.40);
        } else {
            draw_rect(view_index, clipped_left, obstacle_top_y, clipped_right - clipped_left, obstacle_height, 0.92, 0.33, 0.37);
        }
    }
}
