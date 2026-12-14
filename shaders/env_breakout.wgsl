// =========================================================================
// BREAKOUT — PufferLib Ocean GPU Environment (118-dim obs, 3 discrete actions)
// =========================================================================
// Edit constants or reward below and press Run / Ctrl+S / :w to hot-reload!
//
// Actions:
//   0 = Stay    1 = Move Left    2 = Move Right
//
// EnvState layout (shared 64-word GPU struct):
//   float_0 = paddle_pos_x   float_1 = paddle_pos_y   float_2 = ball_pos_x   float_3 = ball_position_y
//   float_4 = ball_vel_x     float_5 = ball_vel_y     float_6 = paddle_width float_7 = ball_speed
//   int_0   = score          int_1   = balls_fired    int_2   = paddle_hits  int_3   = lives_left
//   int_4   = tick           mask_0..mask_3 = 108-bit destroyed-brick bitmask (6 rows x 18 cols)
//   previous_action = action taken on the previous step
// =========================================================================

// --- Quick Tweaks ---
const BREAKOUT_ACTION_STAY: f32  = 0.0;
const BREAKOUT_ACTION_LEFT: f32  = 1.0;
const BREAKOUT_ACTION_RIGHT: f32 = 2.0;

const BREAKOUT_ARENA_WIDTH: f32    = 576.0; // Playfield width (px)
const BREAKOUT_ARENA_HEIGHT: f32   = 330.0; // Playfield height (px)
const BREAKOUT_PADDLE_WIDTH: f32   = 62.0;  // Starting paddle width (halves after top-wall hit)
const BREAKOUT_PADDLE_SPEED: f32   = 620.0; // Paddle horizontal speed (px/sec)
const BREAKOUT_BALL_INITIAL_SPEED: f32 = 256.0;// Initial ball speed (px/sec)
const BREAKOUT_BALL_MAX_SPEED: f32 = 448.0; // Max ball speed after speedups (px/sec)
const BREAKOUT_BALL_SPEED_INC: f32 = 64.0;  // Speed boost every 4 paddle hits
const BREAKOUT_START_LIVES: i32    = 5;     // Lives per episode
const BREAKOUT_SUBSTEPS: i32       = 3;     // Physics frames per agent action (frame skip)

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn breakout_compute_reward(
    brick_points: f32,
    paddle_bounces: f32,
    lives_lost: f32,
    action: f32,
    previous_action: f32,
) -> f32 {
    // Base reward: brick points (top rows = 7, middle = 4, bottom = 1)
    var reward = brick_points;
    return reward;
}

// --- Brick Bitmask Helpers (108 bricks packed across mask_0..mask_3) ---
fn breakout_get_mask_word(state: ptr<function, EnvState>, word_index: u32) -> u32 {
    if (word_index == 0u) { return (*state).mask_0; }
    if (word_index == 1u) { return (*state).mask_1; }
    if (word_index == 2u) { return (*state).mask_2; }
    return (*state).mask_3;
}

fn breakout_brick_alive(state: ptr<function, EnvState>, brick_index: u32) -> bool {
    let word_bits = breakout_get_mask_word(state, brick_index >> 5u);
    return (word_bits & (1u << (brick_index & 31u))) == 0u;
}

fn breakout_destroy_brick(state: ptr<function, EnvState>, brick_index: u32) {
    let bit_mask = 1u << (brick_index & 31u);
    let word_index = brick_index >> 5u;
    if (word_index == 0u) { (*state).mask_0 = (*state).mask_0 | bit_mask; }
    else if (word_index == 1u) { (*state).mask_1 = (*state).mask_1 | bit_mask; }
    else if (word_index == 2u) { (*state).mask_2 = (*state).mask_2 | bit_mask; }
    else { (*state).mask_3 = (*state).mask_3 | bit_mask; }
}

// --- Observations (118 floats: 10 normalized scalars + 108 brick states) ---
fn breakout_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let observation_offset = environment_index * 118u;
    observations[observation_offset + 0u] = (*state).float_0 / BREAKOUT_ARENA_WIDTH;   // paddle_pos_x
    observations[observation_offset + 1u] = (*state).float_1 / BREAKOUT_ARENA_HEIGHT;  // paddle_pos_y
    observations[observation_offset + 2u] = (*state).float_2 / BREAKOUT_ARENA_WIDTH;   // ball_pos_x
    observations[observation_offset + 3u] = (*state).float_3 / BREAKOUT_ARENA_HEIGHT;  // ball_position_y
    observations[observation_offset + 4u] = (*state).float_4 / 512.0;                  // ball_vel_x
    observations[observation_offset + 5u] = (*state).float_5 / 512.0;                  // ball_vel_y
    observations[observation_offset + 6u] = f32((*state).int_1) / 5.0;                 // balls_fired
    observations[observation_offset + 7u] = f32((*state).int_0) / 864.0;               // score (max 864 = 2 boards)
    observations[observation_offset + 8u] = f32((*state).int_3) / 5.0;                 // lives remaining
    observations[observation_offset + 9u] = (*state).float_6 / BREAKOUT_PADDLE_WIDTH;  // paddle_width
    for (var brick_index = 0u; brick_index < 108u; brick_index = brick_index + 1u) {
        observations[observation_offset + 10u + brick_index] = select(1.0, 0.0, breakout_brick_alive(state, brick_index));
    }
}

// --- Reset Helpers ---
fn breakout_reset_round(state: ptr<function, EnvState>) {
    (*state).int_1 = 0;                                // balls_fired (0 triggers serve on next frame)
    (*state).int_2 = 0;                                // hits since round start
    (*state).float_7 = BREAKOUT_BALL_INITIAL_SPEED;       // ball_speed
    (*state).float_6 = BREAKOUT_PADDLE_WIDTH;          // paddle_width
    (*state).float_0 = BREAKOUT_ARENA_WIDTH * 0.5 - 31.0;  // paddle_pos_x centered
    (*state).float_1 = BREAKOUT_ARENA_HEIGHT - 8.0 - 10.0; // paddle_pos_y near bottom
    (*state).float_2 = (*state).float_0 + (31.0 - 16.0);   // ball_pos_x above paddle
    (*state).float_3 = BREAKOUT_ARENA_HEIGHT * 0.5 - 30.0; // ball_position_y mid-screen
    (*state).float_4 = 0.0;                                // ball_vel_x
    (*state).float_5 = 0.0;                                // ball_vel_y
}

fn breakout_reset_state(state: ptr<function, EnvState>) {
    (*state).int_0 = 0;                    // score
    (*state).int_3 = BREAKOUT_START_LIVES; // lives
    (*state).int_4 = 0;                    // tick
    (*state).previous_action = 0.0;            // clear previous action
    (*state).mask_0 = 0u; (*state).mask_1 = 0u; (*state).mask_2 = 0u; (*state).mask_3 = 0u; // all 108 bricks alive
    breakout_reset_round(state);
}

// --- Swept AABB Collision Helpers ---
struct BreakoutCollision {
    hit_frac: f32,    // Earliest hit fraction in (0, 1]
    overlap: f32,     // Tie-breaker overlap length
    position_x: f32,
    position_y: f32,
    velocity_x: f32,
    velocity_y: f32,
    brick_index: i32, // >=0 brick id, -1 paddle, -2 top wall, -3 side wall, -4 no hit
};

fn breakout_test_vertical_line(
    wall_position_x: f32, wall_position_y: f32, wall_height: f32,
    edge_position_x: f32, box_position_y: f32, velocity_x: f32, velocity_y: f32, box_height: f32,
    collision: ptr<function, BreakoutCollision>,
) -> bool {
    let hit_time = (wall_position_x - edge_position_x) / velocity_x;
    let topmost = min(wall_position_y + wall_height, box_position_y + box_height + velocity_y * hit_time);
    let bottommost = max(wall_position_y, box_position_y + velocity_y * hit_time);
    let overlap_length = topmost - bottommost;
    if (overlap_length > 0.0 && hit_time > 0.0 && hit_time <= 1.0
        && (hit_time < (*collision).hit_frac || (hit_time == (*collision).hit_frac && overlap_length > (*collision).overlap))) {
        (*collision).hit_frac = hit_time;
        (*collision).overlap = overlap_length;
        (*collision).position_x = wall_position_x;
        (*collision).position_y = box_position_y + velocity_y * hit_time;
        (*collision).velocity_x = -velocity_x;
        (*collision).velocity_y = velocity_y;
        return true;
    }
    return false;
}

fn breakout_test_horizontal_line(
    wall_position_x: f32, wall_position_y: f32, wall_width: f32,
    box_position_x: f32, edge_position_y: f32, velocity_x: f32, velocity_y: f32, box_width: f32,
    collision: ptr<function, BreakoutCollision>,
) -> bool {
    let hit_time = (wall_position_y - edge_position_y) / velocity_y;
    let rightmost = min(wall_position_x + wall_width, box_position_x + box_width + velocity_x * hit_time);
    let leftmost = max(wall_position_x, box_position_x + velocity_x * hit_time);
    let overlap_length = rightmost - leftmost;
    if (overlap_length > 0.0 && hit_time > 0.0 && hit_time <= 1.0
        && (hit_time < (*collision).hit_frac || (hit_time == (*collision).hit_frac && overlap_length > (*collision).overlap))) {
        (*collision).hit_frac = hit_time;
        (*collision).overlap = overlap_length;
        (*collision).position_x = box_position_x + velocity_x * hit_time;
        (*collision).position_y = wall_position_y;
        (*collision).velocity_x = velocity_x;
        (*collision).velocity_y = -velocity_y;
        return true;
    }
    return false;
}

// --- Single 60 Hz Physics Frame ---
fn breakout_step_frame(
    state: ptr<function, EnvState>,
    action: f32,
    brick_points_out: ptr<function, f32>,
    paddle_bounces_out: ptr<function, f32>,
    lives_lost_out: ptr<function, f32>,
    terminal_out: ptr<function, f32>,
) {
    let frame_delta_time = 1.0 / 60.0;

    // 1. Serve ball or apply paddle action (1=left, 2=right)
    var move_direction = 0.0;
    if ((*state).int_1 == 0) {
        (*state).int_1 = 1;
        let serve_angle = PI / 3.25;
        let step_speed = (*state).float_7 * frame_delta_time;
        (*state).float_5 = cos(serve_angle) * step_speed;
        (*state).float_4 = sin(serve_angle) * step_speed;
        (*state).random_state = xorshift32((*state).random_state);
        if (((*state).random_state & 1u) == 0u) {
            (*state).float_4 = -(*state).float_4;
        }
    } else if (action == 1.0) {
        move_direction = -1.0;
    } else if (action == 2.0) {
        move_direction = 1.0;
    }
    (*state).float_0 = clamp((*state).float_0 + move_direction * BREAKOUT_PADDLE_SPEED * frame_delta_time, 0.0, BREAKOUT_ARENA_WIDTH - (*state).float_6);

    // 2. Keep ball inside arena if pushed out by a corner bounce
    let nudge_offset = BREAKOUT_BALL_MAX_SPEED * 1.1 * frame_delta_time;
    if ((*state).float_2 < 0.0) { (*state).float_2 = (*state).float_2 + nudge_offset; }
    if ((*state).float_2 > BREAKOUT_ARENA_WIDTH) { (*state).float_2 = (*state).float_2 - nudge_offset; }
    if ((*state).float_3 < 0.0) { (*state).float_3 = (*state).float_3 + nudge_offset; }

    var collision = BreakoutCollision(2.0, -1.0, 0.0, 0.0, 0.0, 0.0, -4);
    let ball_position_x = (*state).float_2;
    let ball_position_y = (*state).float_3;
    let ball_velocity_x = (*state).float_4;
    let ball_velocity_y = (*state).float_5;
    let next_ball_position_x = ball_position_x + ball_velocity_x;
    let next_ball_position_y = ball_position_y + ball_velocity_y;

    // 3. Swept collision against 6x18 brick grid (y in [50, 122], each brick 32x12)
    if (min(ball_position_y, next_ball_position_y) < 50.0 + 72.0) {
        let row_start = max(0, i32((min(ball_position_y, next_ball_position_y) - 50.0) / 12.0));
        let row_end = min(5, i32((max(ball_position_y + 32.0, next_ball_position_y + 32.0) - 50.0) / 12.0));
        let column_start = max(0, i32(min(ball_position_x, next_ball_position_x) / 32.0));
        let column_end = min(17, i32(max(ball_position_x + 32.0, next_ball_position_x + 32.0) / 32.0));
        if (row_start <= row_end && column_start <= column_end) {
            for (var brick_row = row_start; brick_row <= row_end; brick_row = brick_row + 1) {
                let brick_position_y = f32(brick_row * 12 + 50);
                for (var brick_column = column_start; brick_column <= column_end; brick_column = brick_column + 1) {
                    let brick_index = u32(brick_row * 18 + brick_column);
                    if (!breakout_brick_alive(state, brick_index)) { continue; }
                    let brick_position_x = f32(brick_column * 32);
                    var hit_brick = false;
                    if (ball_velocity_x > 0.0) {
                        if (breakout_test_vertical_line(brick_position_x, brick_position_y, 12.0, ball_position_x + 32.0, ball_position_y, ball_velocity_x, ball_velocity_y, 32.0, &collision)) {
                            hit_brick = true;
                            collision.position_x = collision.position_x - 32.0;
                        }
                    } else if (ball_velocity_x < 0.0) {
                        if (breakout_test_vertical_line(brick_position_x + 32.0, brick_position_y, 12.0, ball_position_x, ball_position_y, ball_velocity_x, ball_velocity_y, 32.0, &collision)) {
                            hit_brick = true;
                        }
                    }
                    if (ball_velocity_y > 0.0) {
                        if (breakout_test_horizontal_line(brick_position_x, brick_position_y, 32.0, ball_position_x, ball_position_y + 32.0, ball_velocity_x, ball_velocity_y, 32.0, &collision)) {
                            hit_brick = true;
                            collision.position_y = collision.position_y - 32.0;
                        }
                    } else if (ball_velocity_y < 0.0) {
                        if (breakout_test_horizontal_line(brick_position_x, brick_position_y + 12.0, 32.0, ball_position_x, ball_position_y, ball_velocity_x, ball_velocity_y, 32.0, &collision)) {
                            hit_brick = true;
                        }
                    }
                    if (hit_brick) {
                        collision.brick_index = i32(brick_index);
                    }
                }
            }
        }
    }

    // 4. Swept collision against left, right, and top walls
    if (ball_velocity_x < 0.0) {
        if (breakout_test_vertical_line(0.0, 0.0, BREAKOUT_ARENA_HEIGHT, ball_position_x, ball_position_y, ball_velocity_x, ball_velocity_y, 32.0, &collision)) {
            collision.brick_index = -3;
        }
    } else if (ball_velocity_x > 0.0) {
        if (breakout_test_vertical_line(BREAKOUT_ARENA_WIDTH, 0.0, BREAKOUT_ARENA_HEIGHT, ball_position_x + 32.0, ball_position_y, ball_velocity_x, ball_velocity_y, 32.0, &collision)) {
            collision.position_x = collision.position_x - 32.0;
            collision.brick_index = -3;
        }
    }
    if (ball_velocity_y < 0.0) {
        if (breakout_test_horizontal_line(0.0, 0.0, BREAKOUT_ARENA_WIDTH, ball_position_x, ball_position_y, ball_velocity_x, ball_velocity_y, 32.0, &collision)) {
            collision.brick_index = -2;
        }
    }

    // 5. Paddle bounce (hit position controls return angle from -45 deg to +45 deg)
    if (ball_position_y + 32.0 + ball_velocity_y >= (*state).float_1) {
        if (breakout_test_horizontal_line((*state).float_0, (*state).float_1, (*state).float_6, ball_position_x, ball_position_y + 32.0, ball_velocity_x, ball_velocity_y, 32.0, &collision) && collision.hit_frac <= 1.0) {
            collision.position_y = collision.position_y - 32.0;
            collision.brick_index = -1;
            let hit_ratio = ((ball_position_x + 16.0) - (*state).float_0) / (*state).float_6;
            let bounce_angle = -(PI / 4.0) + hit_ratio * (PI / 2.0);
            let step_speed = (*state).float_7 * frame_delta_time;
            (*state).float_4 = sin(bounce_angle) * step_speed;
            (*state).float_5 = -cos(bounce_angle) * step_speed;
            (*state).int_2 = (*state).int_2 + 1;
            *paddle_bounces_out = *paddle_bounces_out + 1.0;
            if ((*state).int_2 % 4 == 0 && (*state).float_7 < BREAKOUT_BALL_MAX_SPEED) {
                (*state).float_7 = (*state).float_7 + BREAKOUT_BALL_SPEED_INC;
            }
            // Clearing all 108 bricks (432 pts) respawns a second full wall
            if ((*state).int_0 == 432) {
                (*state).mask_0 = 0u; (*state).mask_1 = 0u; (*state).mask_2 = 0u; (*state).mask_3 = 0u;
            }
        }
    }

    // 6. Apply earliest collision & award brick points (top rows=7, mid=4, bottom=1)
    if (collision.brick_index != -1 && collision.hit_frac <= 1.0) {
        (*state).float_2 = collision.position_x;
        (*state).float_3 = collision.position_y;
        (*state).float_4 = collision.velocity_x;
        (*state).float_5 = collision.velocity_y;
        if (collision.brick_index >= 0) {
            let points = 7 - 3 * ((collision.brick_index / 18) / 2);
            (*state).int_0 = (*state).int_0 + points;
            breakout_destroy_brick(state, u32(collision.brick_index));
            *brick_points_out = *brick_points_out + f32(points);
            if (collision.brick_index / 18 < 3) {
                (*state).float_7 = BREAKOUT_BALL_MAX_SPEED; // Upper rows boost ball to max speed
            }
        }
        if (collision.brick_index == -2) {
            (*state).float_6 = 31.0; // Hitting the top wall halves the paddle width
        }
    }
    if (collision.brick_index == -4) {
        (*state).float_2 = (*state).float_2 + (*state).float_4;
        (*state).float_3 = (*state).float_3 + (*state).float_5;
    }

    // 7. Ball missed bottom -> lose life; all lives lost or 864 pts -> end episode
    if ((*state).float_3 >= (*state).float_1 + 8.0) {
        (*state).int_3 = (*state).int_3 - 1;
        *lives_lost_out = *lives_lost_out + 1.0;
        breakout_reset_round(state);
    }
    if ((*state).int_3 < 0 || (*state).int_0 == 864) {
        *terminal_out = 1.0;
        (*state).log_score = (*state).log_score + f32((*state).int_0);
        (*state).log_performance = (*state).log_performance + f32((*state).int_0) / 864.0;
        (*state).log_length = (*state).log_length + f32((*state).int_4);
        (*state).log_count = (*state).log_count + 1.0;
        breakout_reset_state(state);
    }
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    breakout_reset_state(&state);
    breakout_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    let action = actions[environment_index];
    let previous_action = state.previous_action;
    var brick_points = 0.0;
    var paddle_bounces = 0.0;
    var lives_lost = 0.0;
    var terminal_flag = 0.0;
    for (var substep = 0; substep < BREAKOUT_SUBSTEPS; substep = substep + 1) {
        state.int_4 = state.int_4 + 1;
        breakout_step_frame(&state, action, &brick_points, &paddle_bounces, &lives_lost, &terminal_flag);
    }
    let step_reward = breakout_compute_reward(
        brick_points,
        paddle_bounces,
        lives_lost,
        action,
        previous_action,
    );
    if (terminal_flag == 0.0) {
        state.previous_action = action;
    }
    rewards[environment_index] = step_reward;
    terminals[environment_index] = terminal_flag;
    breakout_write_observations(environment_index, &state);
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

    let inverse_width = 1.0 / BREAKOUT_ARENA_WIDTH;
    let inverse_height = 1.0 / BREAKOUT_ARENA_HEIGHT;

    // Active bricks (6 rows x 18 columns)
    for (var brick_row = 0u; brick_row < 6u; brick_row = brick_row + 1u) {
        var red = 0.94; var green = 0.34; var blue = 0.34;
        if (brick_row == 1u)      { red = 0.96; green = 0.54; blue = 0.24; }
        else if (brick_row == 2u) { red = 0.96; green = 0.78; blue = 0.24; }
        else if (brick_row == 3u) { red = 0.38; green = 0.86; blue = 0.44; }
        else if (brick_row == 4u) { red = 0.24; green = 0.78; blue = 0.88; }
        else if (brick_row == 5u) { red = 0.52; green = 0.56; blue = 0.96; }
        for (var brick_column = 0u; brick_column < 18u; brick_column = brick_column + 1u) {
            let brick_index = brick_row * 18u + brick_column;
            let word_index = brick_index >> 5u;
            var mask_word = state.mask_3;
            if (word_index == 0u)      { mask_word = state.mask_0; }
            else if (word_index == 1u) { mask_word = state.mask_1; }
            else if (word_index == 2u) { mask_word = state.mask_2; }
            let destroyed = ((mask_word >> (brick_index & 31u)) & 1u) != 0u;
            if (!destroyed) {
                let left_x = f32(brick_column) * 32.0 * inverse_width;
                let top_y = (57.0 + f32(brick_row) * 12.0) * inverse_height;
                draw_rect(view_index, left_x + 0.002, top_y + 0.002, 30.0 * inverse_width, 10.0 * inverse_height, red, green, blue);
            }
        }
    }

    // Paddle & ball
    draw_rect(view_index, state.float_0 * inverse_width, state.float_1 * inverse_height, state.float_6 * inverse_width, 11.0 * inverse_height, 0.15, 0.94, 0.86);
    draw_circle(view_index, (state.float_2 + 5.5) * inverse_width, (state.float_3 + 5.5) * inverse_height, 0.018, 1.0, 0.96, 0.85);
}
