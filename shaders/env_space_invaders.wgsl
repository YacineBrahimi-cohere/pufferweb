// =========================================================================
// SPACE INVADERS — PufferLib Ocean GPU Environment (73-dim obs, 4 actions)
// =========================================================================
// Defend Earth from 5 rows x 11 columns (55) descending alien invaders!
// Edit constants or reward below and press Run / Ctrl+S / :w to hot-reload!
//
// Actions:
//   0 = Stay    1 = Move Left    2 = Move Right    3 = Fire Laser
//
// EnvState layout:
//   float_0 = player_pos_x      float_1 = formation_pos_x   float_2 = formation_pos_y
//   float_3 = laser_pos_x       float_4 = laser_pos_y       float_5 = episode_return
//   extra_floats[0..5] = 3 enemy bullets (position_x, position_y)
//   int_0 = score    int_1 = lives (3)   int_2 = tick
//   int_3 = formation_dir (+1/-1)        int_4 = formation_timer
//   mask_0/mask_1 = 55-bit alive alien bitmask
//   mask_2 = bullet flags | (fire_cooldown << 8) | (alive_count << 16)
//   previous_action = action taken on the previous step
// =========================================================================

// --- Quick Tweaks ---
const INVADERS_ACTION_STAY: f32  = 0.0;
const INVADERS_ACTION_LEFT: f32  = 1.0;
const INVADERS_ACTION_RIGHT: f32 = 2.0;
const INVADERS_ACTION_FIRE: f32  = 3.0;

const INVADERS_PLAYER_SPEED: f32  = 4.0;  // Ship horizontal speed (px/frame)
const INVADERS_LASER_SPEED: f32   = 8.0;  // Player laser upward speed (px/frame)
const INVADERS_ENEMY_BULLET: f32  = 3.0;  // Enemy projectile downward speed (px/frame)
const INVADERS_ENEMY_FIRE_CD: u32 = 45u;  // Frames between enemy shots
const INVADERS_WAVE_BONUS: f32    = 10.0; // Bonus reward for clearing all 55 aliens
const INVADERS_START_LIVES: i32   = 3;    // Player lives per episode
const INVADERS_SUBSTEPS: i32      = 4;    // Physics frames per agent action

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn space_invaders_compute_reward(
    alien_points: f32,
    waves_cleared: f32,
    hits_taken: f32,
    action: f32,
    previous_action: f32,
) -> f32 {
    // Base reward: 0.1 * alien_points + wave bonus - 1.0 per life lost
    var reward = alien_points * 0.1 + waves_cleared * INVADERS_WAVE_BONUS - hits_taken;
    return reward;
}

// --- Alien Bitmask Helpers (55 invaders across mask_0 and mask_1) ---
fn space_invaders_alien_alive(state: ptr<function, EnvState>, alien_index: u32) -> bool {
    if (alien_index < 32u) { return ((*state).mask_0 & (1u << alien_index)) != 0u; }
    return ((*state).mask_1 & (1u << (alien_index - 32u))) != 0u;
}

fn space_invaders_kill_alien(state: ptr<function, EnvState>, alien_index: u32) {
    if (alien_index < 32u) { (*state).mask_0 = (*state).mask_0 & ~(1u << alien_index); }
    else { (*state).mask_1 = (*state).mask_1 & ~(1u << (alien_index - 32u)); }
}

// --- Reset Helpers ---
fn space_invaders_reset_formation(state: ptr<function, EnvState>) {
    (*state).float_1 = 40.0; // formation top-left x
    (*state).float_2 = 50.0; // formation top-left y
    (*state).float_3 = 0.0;  // player bullet x
    (*state).float_4 = 0.0;  // player bullet y
    for (var bullet_slot = 0u; bullet_slot < 6u; bullet_slot = bullet_slot + 1u) {
        (*state).extra_floats[bullet_slot] = 0.0;
    }
    (*state).int_3 = 1;      // moving right (+1) or left (-1)
    (*state).int_4 = 0;      // formation step timer
    (*state).mask_0 = 0xFFFFFFFFu;
    (*state).mask_1 = 0x007FFFFFu; // 32 + 23 = 55 alive aliens
    (*state).mask_2 = (INVADERS_ENEMY_FIRE_CD << 8u) | (55u << 16u);
}

fn space_invaders_reset_state(state: ptr<function, EnvState>) {
    (*state).int_0 = 0;                     // score
    (*state).int_1 = INVADERS_START_LIVES;  // lives
    (*state).int_2 = 0;                     // tick
    (*state).float_5 = 0.0;                 // episode_return
    (*state).previous_action = 0.0;             // clear previous action
    (*state).random_state = xorshift32((*state).random_state);
    (*state).float_0 = f32((*state).random_state % 569u); // random spawn x in [0, 568]
    space_invaders_reset_formation(state);
}

// --- Observations (73 floats: 9 ship/wave scalars + 55 alien flags + 3x3 enemy bullets) ---
fn space_invaders_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let observation_offset = environment_index * 73u;
    let packed_flags = (*state).mask_2;
    let alive_count = (packed_flags >> 16u) & 0xFFu;
    observations[observation_offset + 0u] = (*state).float_0 / 600.0;
    observations[observation_offset + 1u] = select(0.0, 1.0, (packed_flags & 1u) != 0u);
    observations[observation_offset + 2u] = (*state).float_3 / 600.0;
    observations[observation_offset + 3u] = (*state).float_4 / 480.0;
    observations[observation_offset + 4u] = select(0.0, 1.0, (*state).int_3 > 0);
    observations[observation_offset + 5u] = (*state).float_1 / 600.0;
    observations[observation_offset + 6u] = (*state).float_2 / 480.0;
    observations[observation_offset + 7u] = f32(alive_count) / 55.0;
    observations[observation_offset + 8u] = f32((*state).int_1) / 3.0;
    for (var alien_index = 0u; alien_index < 55u; alien_index = alien_index + 1u) {
        observations[observation_offset + 9u + alien_index] = select(0.0, 1.0, space_invaders_alien_alive(state, alien_index));
    }
    for (var bullet_index = 0u; bullet_index < 3u; bullet_index = bullet_index + 1u) {
        let bullet_active = (packed_flags & (1u << (1u + bullet_index))) != 0u;
        observations[observation_offset + 64u + bullet_index * 3u + 0u] = select(0.0, 1.0, bullet_active);
        observations[observation_offset + 64u + bullet_index * 3u + 1u] = (*state).extra_floats[bullet_index * 2u + 0u] / 600.0;
        observations[observation_offset + 64u + bullet_index * 3u + 2u] = (*state).extra_floats[bullet_index * 2u + 1u] / 480.0;
    }
}

fn space_invaders_boxes_overlap(
    box_a_position_x: f32, box_a_position_y: f32, box_a_width: f32, box_a_height: f32,
    box_b_position_x: f32, box_b_position_y: f32, box_b_width: f32, box_b_height: f32,
) -> bool {
    return box_a_position_x < box_b_position_x + box_b_width
        && box_a_position_x + box_a_width > box_b_position_x
        && box_a_position_y < box_b_position_y + box_b_height
        && box_a_position_y + box_a_height > box_b_position_y;
}

// --- Single Simulation Frame ---
fn space_invaders_step_frame(
    state: ptr<function, EnvState>,
    action_code: i32,
    alien_points_out: ptr<function, f32>,
    waves_cleared_out: ptr<function, f32>,
    hits_taken_out: ptr<function, f32>,
    terminal_out: ptr<function, f32>,
) {
    var packed_flags = (*state).mask_2;
    var player_laser_active = (packed_flags & 1u) != 0u;
    var enemy_bullet_0_active = (packed_flags & 2u) != 0u;
    var enemy_bullet_1_active = (packed_flags & 4u) != 0u;
    var enemy_bullet_2_active = (packed_flags & 8u) != 0u;
    var fire_cooldown = (packed_flags >> 8u) & 0xFFu;
    var alive_count = (packed_flags >> 16u) & 0xFFu;

    // 1. Player movement & laser fire (1 active player shot at a time)
    if (action_code == 1) { (*state).float_0 = (*state).float_0 - INVADERS_PLAYER_SPEED; }
    else if (action_code == 2) { (*state).float_0 = (*state).float_0 + INVADERS_PLAYER_SPEED; }
    (*state).float_0 = clamp((*state).float_0, 0.0, 568.0);

    if (action_code == 3 && !player_laser_active) {
        (*state).float_3 = (*state).float_0 + 14.0; // centered on 32px ship
        (*state).float_4 = 424.0;                   // just above player_y (434)
        player_laser_active = true;
    }

    // 2. Advance player laser & enemy projectiles
    if (player_laser_active) {
        (*state).float_4 = (*state).float_4 - INVADERS_LASER_SPEED;
        if ((*state).float_4 + 10.0 < 0.0) { player_laser_active = false; }
    }
    if (enemy_bullet_0_active) {
        (*state).extra_floats[1] = (*state).extra_floats[1] + INVADERS_ENEMY_BULLET;
        if ((*state).extra_floats[1] > 480.0) { enemy_bullet_0_active = false; }
    }
    if (enemy_bullet_1_active) {
        (*state).extra_floats[3] = (*state).extra_floats[3] + INVADERS_ENEMY_BULLET;
        if ((*state).extra_floats[3] > 480.0) { enemy_bullet_1_active = false; }
    }
    if (enemy_bullet_2_active) {
        (*state).extra_floats[5] = (*state).extra_floats[5] + INVADERS_ENEMY_BULLET;
        if ((*state).extra_floats[5] > 480.0) { enemy_bullet_2_active = false; }
    }

    // 3. March alien formation sideways (speeds up as fewer aliens remain; drops 12px at edges)
    var march_interval = i32((30u * alive_count) / 55u);
    if (march_interval < 2) { march_interval = 2; }
    (*state).int_4 = (*state).int_4 + 1;
    if ((*state).int_4 >= march_interval) {
        (*state).int_4 = 0;
        if (alive_count > 0u) {
            var min_column = 11u;
            var max_column = 0u;
            for (var column_index = 0u; column_index < 11u; column_index = column_index + 1u) {
                var column_has_alien = false;
                for (var row_index = 0u; row_index < 5u; row_index = row_index + 1u) {
                    if (space_invaders_alien_alive(state, row_index * 11u + column_index)) {
                        column_has_alien = true;
                        break;
                    }
                }
                if (column_has_alien) {
                    if (column_index < min_column) { min_column = column_index; }
                    max_column = column_index;
                }
            }
            let left_edge_x = (*state).float_1 + f32(min_column) * 40.0;
            let right_edge_x = (*state).float_1 + f32(max_column) * 40.0 + 24.0;
            let step_delta_x = f32((*state).int_3 * 8);
            if (left_edge_x + step_delta_x < 0.0 || right_edge_x + step_delta_x > 600.0) {
                (*state).int_3 = -(*state).int_3;
                (*state).float_2 = (*state).float_2 + 12.0;
            } else {
                (*state).float_1 = (*state).float_1 + step_delta_x;
            }
        }
    }

    // 4. Random bottom-row alien fires downward (up to 3 active enemy bullets)
    if (fire_cooldown > 0u) {
        fire_cooldown = fire_cooldown - 1u;
    } else {
        var free_slot = -1;
        if (!enemy_bullet_0_active) { free_slot = 0; }
        else if (!enemy_bullet_1_active) { free_slot = 1; }
        else if (!enemy_bullet_2_active) { free_slot = 2; }
        if (free_slot >= 0 && alive_count > 0u) {
            for (var attempt = 0; attempt < 6; attempt = attempt + 1) {
                (*state).random_state = xorshift32((*state).random_state);
                let chosen_column = (*state).random_state % 11u;
                var shooter_row = -1;
                for (var scan_row = 4; scan_row >= 0; scan_row = scan_row - 1) {
                    if (space_invaders_alien_alive(state, u32(scan_row) * 11u + chosen_column)) {
                        shooter_row = scan_row;
                        break;
                    }
                }
                if (shooter_row >= 0) {
                    let bullet_position_x = (*state).float_1 + f32(chosen_column) * 40.0 + 10.0;
                    let bullet_position_y = (*state).float_2 + f32(shooter_row) * 28.0 + 16.0;
                    let slot_u32 = u32(free_slot);
                    (*state).extra_floats[slot_u32 * 2u + 0u] = bullet_position_x;
                    (*state).extra_floats[slot_u32 * 2u + 1u] = bullet_position_y;
                    if (free_slot == 0) { enemy_bullet_0_active = true; }
                    else if (free_slot == 1) { enemy_bullet_1_active = true; }
                    else { enemy_bullet_2_active = true; }
                    fire_cooldown = INVADERS_ENEMY_FIRE_CD;
                    break;
                }
            }
        }
    }

    // 5. Player laser vs aliens (top row = 30 pts, mid = 20 pts, bottom = 10 pts)
    if (player_laser_active && alive_count > 0u) {
        let laser_left = (*state).float_3;
        let laser_right = laser_left + 4.0;
        let laser_top = (*state).float_4;
        let laser_bottom = laser_top + 10.0;
        var hit_alien = false;
        for (var column_index = 0u; column_index < 11u; column_index = column_index + 1u) {
            let alien_position_x = (*state).float_1 + f32(column_index) * 40.0;
            if (laser_right <= alien_position_x || laser_left >= alien_position_x + 24.0) { continue; }
            for (var row_index = 0u; row_index < 5u; row_index = row_index + 1u) {
                let alien_index = row_index * 11u + column_index;
                if (!space_invaders_alien_alive(state, alien_index)) { continue; }
                let alien_position_y = (*state).float_2 + f32(row_index) * 28.0;
                if (laser_bottom <= alien_position_y || laser_top >= alien_position_y + 16.0) { continue; }
                space_invaders_kill_alien(state, alien_index);
                alive_count = alive_count - 1u;
                player_laser_active = false;
                let points = select(select(10, 20, row_index <= 2u), 30, row_index == 0u);
                (*state).int_0 = (*state).int_0 + points;
                *alien_points_out = *alien_points_out + f32(points);
                hit_alien = true;
                break;
            }
            if (hit_alien) { break; }
        }
    }

    // 6. Enemy bullet vs player & invasion check
    var player_hit = false;
    if (enemy_bullet_0_active && space_invaders_boxes_overlap((*state).extra_floats[0], (*state).extra_floats[1], 4.0, 10.0, (*state).float_0, 434.0, 32.0, 16.0)) {
        enemy_bullet_0_active = false;
        player_hit = true;
    } else if (enemy_bullet_1_active && space_invaders_boxes_overlap((*state).extra_floats[2], (*state).extra_floats[3], 4.0, 10.0, (*state).float_0, 434.0, 32.0, 16.0)) {
        enemy_bullet_1_active = false;
        player_hit = true;
    } else if (enemy_bullet_2_active && space_invaders_boxes_overlap((*state).extra_floats[4], (*state).extra_floats[5], 4.0, 10.0, (*state).float_0, 434.0, 32.0, 16.0)) {
        enemy_bullet_2_active = false;
        player_hit = true;
    }

    var invaded = false;
    if (alive_count > 0u) {
        var lowest_row = 0u;
        for (var row_index = 0u; row_index < 5u; row_index = row_index + 1u) {
            for (var column_index = 0u; column_index < 11u; column_index = column_index + 1u) {
                if (space_invaders_alien_alive(state, row_index * 11u + column_index)) {
                    lowest_row = row_index;
                    break;
                }
            }
        }
        let formation_bottom_y = (*state).float_2 + f32(lowest_row) * 28.0 + 16.0;
        invaded = (formation_bottom_y >= 434.0);
    }

    if (player_hit) {
        (*state).int_1 = (*state).int_1 - 1;
        *hits_taken_out = *hits_taken_out + 1.0;
    }

    // Repack bullet/cooldown/alive flags into mask_2
    (*state).mask_2 = select(0u, 1u, player_laser_active)
        | select(0u, 2u, enemy_bullet_0_active)
        | select(0u, 4u, enemy_bullet_1_active)
        | select(0u, 8u, enemy_bullet_2_active)
        | (fire_cooldown << 8u)
        | (alive_count << 16u);

    // Wave cleared -> spawn next wave
    if (alive_count == 0u) {
        *waves_cleared_out = *waves_cleared_out + 1.0;
        space_invaders_reset_formation(state);
    }

    if ((*state).int_1 <= 0 || invaded) {
        *terminal_out = 1.0;
        let alive_now = ((*state).mask_2 >> 16u) & 0xFFu;
        (*state).log_score = (*state).log_score + f32((*state).int_0);
        (*state).log_performance = (*state).log_performance + f32(55u - alive_now) / 55.0;
        (*state).log_length = (*state).log_length + f32((*state).int_2);
        (*state).log_count = (*state).log_count + 1.0;
        space_invaders_reset_state(state);
    }
}

fn space_invaders_step_environment(environment_index: u32, state: ptr<function, EnvState>, action: f32) {
    let previous_action = (*state).previous_action;
    let action_code = i32(action);
    var alien_points = 0.0;
    var waves_cleared = 0.0;
    var hits_taken = 0.0;
    var terminal_flag = 0.0;
    for (var substep = 0; substep < INVADERS_SUBSTEPS; substep = substep + 1) {
        (*state).int_2 = (*state).int_2 + 1;
        space_invaders_step_frame(state, action_code, &alien_points, &waves_cleared, &hits_taken, &terminal_flag);
        if (terminal_flag != 0.0) { break; }
    }
    let step_reward = space_invaders_compute_reward(
        alien_points,
        waves_cleared,
        hits_taken,
        action,
        previous_action,
    );
    if (terminal_flag == 0.0) {
        (*state).float_5 = (*state).float_5 + step_reward;
        (*state).previous_action = action;
    }
    rewards[environment_index] = step_reward;
    terminals[environment_index] = terminal_flag;
    space_invaders_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    space_invaders_reset_state(&state);
    space_invaders_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    space_invaders_step_environment(environment_index, &state, actions[environment_index]);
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
    draw_background(view_index, 0.02, 0.04, 0.07);

    let inverse_width = 1.0 / 224.0;
    let inverse_height = 1.0 / 256.0;

    // 55 alien invaders (5 rows x 11 columns)
    for (var alien_row = 0u; alien_row < 5u; alien_row = alien_row + 1u) {
        var red = 0.95; var green = 0.36; var blue = 0.45;
        if (alien_row >= 1u && alien_row <= 2u) { red = 0.96; green = 0.72; blue = 0.25; }
        else if (alien_row >= 3u)               { red = 0.40; green = 0.92; blue = 0.55; }
        for (var alien_column = 0u; alien_column < 11u; alien_column = alien_column + 1u) {
            let alien_index = alien_row * 11u + alien_column;
            var alive = false;
            if (alien_index < 32u) { alive = (state.mask_0 & (1u << alien_index)) != 0u; }
            else { alive = (state.mask_1 & (1u << (alien_index - 32u))) != 0u; }
            if (alive) {
                let left_x = (state.float_1 + f32(alien_column) * 16.0) * inverse_width;
                let top_y = (state.float_2 + f32(alien_row) * 14.0) * inverse_height;
                draw_rect(view_index, left_x, top_y, 11.0 * inverse_width, 8.0 * inverse_height, red, green, blue);
            }
        }
    }

    // Player laser & enemy bullets
    if ((state.mask_2 & 1u) != 0u) {
        draw_rect(view_index, state.float_3 * inverse_width, state.float_4 * inverse_height, 3.0 * inverse_width, 10.0 * inverse_height, 0.35, 1.0, 0.95);
    }
    for (var bullet_index = 0u; bullet_index < 3u; bullet_index = bullet_index + 1u) {
        if ((state.mask_2 & (1u << (bullet_index + 1u))) != 0u) {
            draw_rect(view_index, state.extra_floats[bullet_index * 2u] * inverse_width, state.extra_floats[bullet_index * 2u + 1u] * inverse_height, 3.0 * inverse_width, 8.0 * inverse_height, 1.0, 0.42, 0.35);
        }
    }

    // Player ship
    draw_rect(view_index, state.float_0 * inverse_width, 228.0 * inverse_height, 16.0 * inverse_width, 10.0 * inverse_height, 0.18, 0.95, 0.85);
}
