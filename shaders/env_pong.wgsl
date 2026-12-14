// =========================================================================
// PONG — PufferLib Ocean GPU Environment (8-dim obs, 3 discrete actions)
// =========================================================================
// Edit the constants or reward function below and press Run / Ctrl+S / :w
// to hot-reload on the GPU!
//
// Actions (right paddle = RL agent, left paddle = scripted opponent):
//   0 = Stay    1 = Move Down (+Y)    2 = Move Up (-Y)
//
// EnvState layout:
//   float_0 = opponent_paddle_y   float_1 = agent_paddle_position_y
//   float_2 = ball_pos_x          float_3 = ball_position_y
//   float_4 = ball_vel_x          float_5 = ball_vel_y
//   int_0   = opponent_score      int_1   = agent_score
//   int_2   = tick                previous_action = previous step action
// =========================================================================

// --- Quick Tweaks ---
const PONG_ACTION_STAY: f32 = 0.0;
const PONG_ACTION_DOWN: f32 = 1.0;
const PONG_ACTION_UP: f32   = 2.0;

const PONG_COURT_WIDTH: f32  = 500.0; // Court width
const PONG_COURT_HEIGHT: f32 = 640.0; // Court height
const PONG_PADDLE_HEIGHT: f32 = 70.0; // Paddle height
const PONG_BALL_SIZE: f32    = 32.0;  // Ball square size
const PONG_PADDLE_SPEED: f32 = 8.0;   // Paddle speed per substep (both player & AI)
const PONG_BALL_SPEED_X: f32 = 10.0;  // Horizontal ball speed
const PONG_SPIN_ADD: f32     = 3.0;   // Vertical spin added by moving right paddle
const PONG_WIN_SCORE: i32    = 21;    // Points required to win a match
const PONG_SUBSTEPS: i32     = 8;     // Physics substeps per agent action

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn pong_compute_reward(
    point_delta: f32,
    agent_hit_ball: bool,
    agent_paddle_position_y: f32,
    ball_position_y: f32,
    action: f32,
    previous_action: f32,
) -> f32 {
    // Base reward: +1.0 when agent scores, -1.0 when opponent scores
    var reward = point_delta;
    return reward;
}

// --- Observations (8 normalized floats) ---
fn pong_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let observation_offset = environment_index * 8u;
    let min_paddle_position_y = -35.0;
    let max_paddle_position_y = PONG_COURT_HEIGHT - 35.0;
    observations[observation_offset + 0u] = ((*state).float_0 - min_paddle_position_y) / (max_paddle_position_y - min_paddle_position_y); // opponent paddle y
    observations[observation_offset + 1u] = ((*state).float_1 - min_paddle_position_y) / (max_paddle_position_y - min_paddle_position_y); // agent paddle y
    observations[observation_offset + 2u] = (*state).float_2 / PONG_COURT_WIDTH;                               // ball x
    observations[observation_offset + 3u] = (*state).float_3 / PONG_COURT_HEIGHT;                              // ball y
    observations[observation_offset + 4u] = ((*state).float_4 + 10.0) / 20.0;                                  // ball vx
    observations[observation_offset + 5u] = ((*state).float_5 + 13.0) / 26.0;                                  // ball vy
    observations[observation_offset + 6u] = f32((*state).int_0) / f32(PONG_WIN_SCORE);                         // opponent score
    observations[observation_offset + 7u] = f32((*state).int_1) / f32(PONG_WIN_SCORE);                         // agent score
}

// --- Reset Helpers ---
fn pong_reset_round(state: ptr<function, EnvState>) {
    (*state).float_0 = PONG_COURT_HEIGHT * 0.5 - 35.0;  // left (AI) paddle y
    (*state).float_1 = PONG_COURT_HEIGHT * 0.5 - 35.0;  // right (agent) paddle y
    (*state).float_2 = PONG_COURT_WIDTH / 5.0;          // ball serve x
    (*state).float_3 = PONG_COURT_HEIGHT * 0.5 - 16.0;  // ball serve y
    (*state).float_4 = PONG_BALL_SPEED_X;               // serve toward agent
    (*state).random_state = xorshift32((*state).random_state);
    (*state).float_5 = select(-1.0, 1.0, ((*state).random_state & 1u) != 0u);
    (*state).int_2 = 0;                                 // round tick
}

fn pong_reset_state(state: ptr<function, EnvState>) {
    (*state).int_0 = 0;         // opponent score
    (*state).int_1 = 0;         // agent score
    (*state).previous_action = 0.0; // clear previous action
    pong_reset_round(state);
}

// --- Physics, Controls & Scoring ---
fn pong_step_environment(environment_index: u32, state: ptr<function, EnvState>, action: f32) {
    let previous_action = (*state).previous_action;
    let min_paddle_position_y = -35.0;
    let max_paddle_position_y = PONG_COURT_HEIGHT - 35.0;
    (*state).int_2 = (*state).int_2 + 1;
    var point_delta = 0.0;
    var terminal_flag = 0.0;
    var agent_hit_ball = false;

    // Decode action into paddle velocity sign
    var paddle_direction = 0.0;
    if (action == 1.0) { paddle_direction = 1.0; }
    else if (action == 2.0) { paddle_direction = -1.0; }

    var round_ended = false;
    for (var substep = 0; substep < PONG_SUBSTEPS; substep = substep + 1) {
        if (round_ended) { break; }

        // Move agent (right) paddle & scripted tracking opponent (left) paddle
        (*state).float_1 = clamp((*state).float_1 + PONG_PADDLE_SPEED * paddle_direction, min_paddle_position_y, max_paddle_position_y);
        let opponent_delta = clamp((*state).float_3 - ((*state).float_0 + 35.0), -PONG_PADDLE_SPEED, PONG_PADDLE_SPEED);
        (*state).float_0 = clamp((*state).float_0 + opponent_delta, min_paddle_position_y, max_paddle_position_y);

        // Advance ball & bounce off top/bottom walls
        (*state).float_2 = (*state).float_2 + (*state).float_4;
        (*state).float_3 = (*state).float_3 + (*state).float_5;
        if ((*state).float_3 < 0.0 || (*state).float_3 + PONG_BALL_SIZE > PONG_COURT_HEIGHT) {
            (*state).float_5 = -(*state).float_5;
        }

        // Left wall: opponent deflects or agent scores +1
        if ((*state).float_2 < 0.0) {
            if ((*state).float_3 + PONG_BALL_SIZE > (*state).float_0 && (*state).float_3 < (*state).float_0 + PONG_PADDLE_HEIGHT) {
                (*state).float_4 = -(*state).float_4;
            } else {
                (*state).int_1 = (*state).int_1 + 1;
                point_delta = 1.0;
                if ((*state).int_1 == PONG_WIN_SCORE) {
                    terminal_flag = 1.0;
                    let match_margin = f32((*state).int_1) - f32((*state).int_0);
                    (*state).log_score = (*state).log_score + match_margin;
                    (*state).log_performance = (*state).log_performance + f32((*state).int_1) / f32((*state).int_0 + (*state).int_1);
                    (*state).log_length = (*state).log_length + f32((*state).int_2);
                    (*state).log_count = (*state).log_count + 1.0;
                    pong_reset_state(state);
                } else {
                    pong_reset_round(state);
                }
                round_ended = true;
            }
        // Right wall: agent deflects (with paddle spin) or opponent scores -1
        } else if ((*state).float_2 + PONG_BALL_SIZE > PONG_COURT_WIDTH) {
            if ((*state).float_3 + PONG_BALL_SIZE > (*state).float_1 && (*state).float_3 < (*state).float_1 + PONG_PADDLE_HEIGHT) {
                agent_hit_ball = true;
                (*state).float_4 = -(*state).float_4;
                (*state).float_5 = clamp((*state).float_5 + PONG_SPIN_ADD * paddle_direction, -13.0, 13.0);
                if (abs((*state).float_5) < 0.01) { (*state).float_5 = 3.0; }
                (*state).float_2 = clamp((*state).float_2, 0.0, PONG_COURT_WIDTH - PONG_BALL_SIZE);
                (*state).float_3 = clamp((*state).float_3, 0.0, PONG_COURT_HEIGHT - PONG_BALL_SIZE);
            } else {
                (*state).int_0 = (*state).int_0 + 1;
                point_delta = -1.0;
                if ((*state).int_0 == PONG_WIN_SCORE) {
                    terminal_flag = 1.0;
                    let match_margin = f32((*state).int_1) - f32((*state).int_0);
                    (*state).log_score = (*state).log_score + match_margin;
                    (*state).log_performance = (*state).log_performance + f32((*state).int_1) / f32((*state).int_0 + (*state).int_1);
                    (*state).log_length = (*state).log_length + f32((*state).int_2);
                    (*state).log_count = (*state).log_count + 1.0;
                    pong_reset_state(state);
                } else {
                    pong_reset_round(state);
                }
                round_ended = true;
            }
        }
    }

    let step_reward = pong_compute_reward(
        point_delta,
        agent_hit_ball,
        (*state).float_1,
        (*state).float_3,
        action,
        previous_action,
    );
    if (terminal_flag == 0.0) {
        (*state).previous_action = action;
    }
    rewards[environment_index] = step_reward;
    terminals[environment_index] = terminal_flag;
    pong_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    pong_reset_state(&state);
    pong_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    pong_step_environment(environment_index, &state, actions[environment_index]);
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

    let inverse_width = 1.0 / PONG_COURT_WIDTH;
    let inverse_height = 1.0 / PONG_COURT_HEIGHT;

    draw_line(view_index, 0.5, 0.0, 0.5, 1.0, 0.14, 0.30, 0.35);
    // Scripted opponent paddle (left, coral) and RL agent paddle (right, cyan)
    draw_rect(view_index, 32.0 * inverse_width, state.float_0 * inverse_height, 14.0 * inverse_width, PONG_PADDLE_HEIGHT * inverse_height, 0.94, 0.42, 0.38);
    draw_rect(view_index, (PONG_COURT_WIDTH - 46.0) * inverse_width, state.float_1 * inverse_height, 14.0 * inverse_width, PONG_PADDLE_HEIGHT * inverse_height, 0.15, 0.94, 0.85);
    // Ball
    draw_rect(view_index, state.float_2 * inverse_width, state.float_3 * inverse_height, PONG_BALL_SIZE * inverse_width, PONG_BALL_SIZE * inverse_height, 1.0, 0.95, 0.72);
}
