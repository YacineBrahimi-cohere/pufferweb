// =========================================================================
// DOUBLE PENDULUM — PufferLib Ocean GPU Environment (10-dim obs, 3 actions)
// =========================================================================
// Swing up a two-link pendulum from hanging down (angle=PI) and balance it
// upright (angle=0)! Edit constants or reward below & press Run / Ctrl+S / :w.
//
// Actions:
//   0 = Push Left (-PENDULUM_FORCE)   1 = Coast (0)   2 = Push Right (+PENDULUM_FORCE)
//
// EnvState layout:
//   float_0 = cart_position       float_1 = cart_vel
//   float_2 = angle_link1    float_3 = omega_link1
//   float_4 = angle_link2    float_5 = omega_link2
//   float_6 = best_height    float_7 = episode_return
//   int_0   = tick           int_1   = upright_run
//   int_2   = max_upright    int_3   = upright_count
//   previous_action = action taken on the previous step
// =========================================================================

// --- Quick Tweaks ---
const PENDULUM_ACTION_LEFT: f32  = 0.0;
const PENDULUM_ACTION_COAST: f32 = 1.0;
const PENDULUM_ACTION_RIGHT: f32 = 2.0;

const PENDULUM_FORCE: f32     = 10.0; // Cart push force (N)
const PENDULUM_TIMESTEP: f32  = 0.02; // Euler integration step (50 Hz)
const PENDULUM_POSITION_LIMIT: f32 = 5.0;  // Track half-width before termination
const PENDULUM_MAX_STEPS: i32 = 600;  // Episode horizon (12 seconds)

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn double_pendulum_compute_reward(
    tip_height: f32,
    previous_best_height: f32,
    is_stable_upright: bool,
    solver_failed: bool,
    action: f32,
    previous_action: f32,
) -> f32 {
    if (solver_failed) {
        return 0.0;
    }
    // Progress reward for reaching a new peak tip height
    var reward = max(0.0, tip_height - previous_best_height);
    if (tip_height > previous_best_height && tip_height > 0.9) {
        reward = reward + 0.05 * (tip_height - 0.9) / 0.1;
    }
    // Bonus every tick held stably upright near the top
    if (is_stable_upright) {
        reward = reward + 0.1;
    }
    return reward;
}

// --- Geometry & Energy Helpers ---
fn double_pendulum_wrap_pi(angle_radians: f32) -> f32 {
    var wrapped = angle_radians;
    for (var iter = 0; iter < 8; iter = iter + 1) {
        if (wrapped > PI) { wrapped = wrapped - 2.0 * PI; }
        else if (wrapped < -PI) { wrapped = wrapped + 2.0 * PI; }
        else { break; }
    }
    return wrapped;
}

// Normalized tip height: 0.0 = hanging straight down, 1.0 = balanced straight up
fn double_pendulum_tip_height(angle_1: f32, angle_2: f32) -> f32 {
    let tip_position_y = 0.5 * cos(angle_1) + 0.5 * cos(angle_2);
    return 0.5 * (tip_position_y + 1.0);
}

fn double_pendulum_normalized_energy(state: ptr<function, EnvState>) -> f32 {
    let cos_1 = cos((*state).float_2);
    let sin_1 = sin((*state).float_2);
    let cos_2 = cos((*state).float_4);
    let sin_2 = sin((*state).float_4);
    let link1_velocity_x = (*state).float_1 + 0.5 * cos_1 * (*state).float_3;
    let link1_velocity_y = -0.5 * sin_1 * (*state).float_3;
    let link2_velocity_x = link1_velocity_x + 0.5 * cos_2 * (*state).float_5;
    let link2_velocity_y = link1_velocity_y - 0.5 * sin_2 * (*state).float_5;
    let kinetic = 0.5 * (*state).float_1 * (*state).float_1
        + 0.05 * (link1_velocity_x * link1_velocity_x + link1_velocity_y * link1_velocity_y)
        + 0.05 * (link2_velocity_x * link2_velocity_x + link2_velocity_y * link2_velocity_y);
    let link1_position_y = 0.5 * cos_1;
    let link2_position_y = link1_position_y + 0.5 * cos_2;
    let potential = 0.98 * link1_position_y + 0.98 * link2_position_y;
    return (kinetic + potential + 1.47) / 2.94;
}

// --- Observations (10 floats) ---
fn double_pendulum_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let observation_offset = environment_index * 10u;
    observations[observation_offset + 0u] = (*state).float_0 / PENDULUM_POSITION_LIMIT;                 // cart position
    observations[observation_offset + 1u] = (*state).float_1 / 10.0;                               // cart velocity
    observations[observation_offset + 2u] = sin((*state).float_2);                                 // link 1 sin
    observations[observation_offset + 3u] = cos((*state).float_2);                                 // link 1 cos
    observations[observation_offset + 4u] = (*state).float_3 / 15.0;                               // link 1 omega
    observations[observation_offset + 5u] = sin((*state).float_4);                                 // link 2 sin
    observations[observation_offset + 6u] = cos((*state).float_4);                                 // link 2 cos
    observations[observation_offset + 7u] = (*state).float_5 / 15.0;                               // link 2 omega
    observations[observation_offset + 8u] = double_pendulum_tip_height((*state).float_2, (*state).float_4);
    observations[observation_offset + 9u] = double_pendulum_normalized_energy(state) * 0.5;
}

// --- Reset (starts hanging near bottom: angle_1, angle_2 ~ PI) ---
fn double_pendulum_reset_state(state: ptr<function, EnvState>) {
    (*state).random_state = xorshift32((*state).random_state); (*state).float_0 = random_float((*state).random_state) * 0.08 - 0.04;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_1 = random_float((*state).random_state) * 0.08 - 0.04;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_2 = PI + random_float((*state).random_state) * 0.16 - 0.08;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_3 = random_float((*state).random_state) * 0.08 - 0.04;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_4 = PI + random_float((*state).random_state) * 0.16 - 0.08;
    (*state).random_state = xorshift32((*state).random_state); (*state).float_5 = random_float((*state).random_state) * 0.08 - 0.04;
    (*state).float_6 = 0.0;     // best_height
    (*state).float_7 = 0.0;     // episode_return
    (*state).int_0 = 0;         // tick
    (*state).int_1 = 0;         // upright_run
    (*state).int_2 = 0;         // max_upright
    (*state).int_3 = 0;         // upright_count
    (*state).previous_action = 0.0; // clear previous action
}

// Analytical 3x3 linear solver via cofactors for coupled Euler-Lagrange mass matrix
fn double_pendulum_solve_3x3(mass_matrix: mat3x3<f32>, rhs_vec: vec3<f32>) -> vec4<f32> {
    let m00 = mass_matrix[0][0]; let m01 = mass_matrix[0][1]; let m02 = mass_matrix[0][2];
    let m10 = mass_matrix[1][0]; let m11 = mass_matrix[1][1]; let m12 = mass_matrix[1][2];
    let m20 = mass_matrix[2][0]; let m21 = mass_matrix[2][1]; let m22 = mass_matrix[2][2];
    let cof00 = m11 * m22 - m12 * m21;
    let cof01 = -(m10 * m22 - m12 * m20);
    let cof02 = m10 * m21 - m11 * m20;
    let det = m00 * cof00 + m01 * cof01 + m02 * cof02;
    if (abs(det) < 1e-10) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let inverse_determinant = 1.0 / det;
    let cof10 = -(m01 * m22 - m02 * m21);
    let cof11 = m00 * m22 - m02 * m20;
    let cof12 = -(m00 * m21 - m01 * m20);
    let cof20 = m01 * m12 - m02 * m11;
    let cof21 = -(m00 * m12 - m02 * m10);
    let cof22 = m00 * m11 - m01 * m10;
    let sol_0 = (cof00 * rhs_vec.x + cof10 * rhs_vec.y + cof20 * rhs_vec.z) * inverse_determinant;
    let sol_1 = (cof01 * rhs_vec.x + cof11 * rhs_vec.y + cof21 * rhs_vec.z) * inverse_determinant;
    let sol_2 = (cof02 * rhs_vec.x + cof12 * rhs_vec.y + cof22 * rhs_vec.z) * inverse_determinant;
    return vec4<f32>(sol_0, sol_1, sol_2, 1.0);
}

// --- Physics, Rewards & Termination ---
fn double_pendulum_step_environment(environment_index: u32, state: ptr<function, EnvState>, action: f32) {
    let previous_action = (*state).previous_action;
    var push_force = 0.0;
    if (action < 0.5) { push_force = -PENDULUM_FORCE; }
    else if (action > 1.5) { push_force = PENDULUM_FORCE; }

    let angle_1 = (*state).float_2;
    let angle_2 = (*state).float_4;
    let omega_1 = (*state).float_3;
    let omega_2 = (*state).float_5;
    let cos_1 = cos(angle_1);
    let sin_1 = sin(angle_1);
    let cos_2 = cos(angle_2);
    let sin_2 = sin(angle_2);
    let cos_diff = cos(angle_1 - angle_2);
    let sin_diff = sin(angle_1 - angle_2);

    // Coupled Lagrangian dynamics: m0=1.0, m1=0.1, m2=0.1, l1=0.5, l2=0.5, g=9.8
    let mass_matrix = mat3x3<f32>(
        vec3<f32>(1.2 + 1e-8, 0.1 * cos_1, 0.05 * cos_2),
        vec3<f32>(0.1 * cos_1, 0.05 + 1e-8, 0.025 * cos_diff),
        vec3<f32>(0.05 * cos_2, 0.025 * cos_diff, 0.025 + 1e-8)
    );
    let rhs_vec = vec3<f32>(
        push_force + 0.1 * sin_1 * omega_1 * omega_1 + 0.05 * sin_2 * omega_2 * omega_2,
        0.98 * sin_1 - 0.025 * sin_diff * omega_2 * omega_2,
        0.49 * sin_2 + 0.025 * sin_diff * omega_1 * omega_1
    );
    let solution = double_pendulum_solve_3x3(mass_matrix, rhs_vec);
    let solver_failed = (solution.w < 0.5);
    if (!solver_failed) {
        let accel_cart = clamp(solution.x, -1.0e5, 1.0e5);
        let accel_link1 = clamp(solution.y, -1.0e5, 1.0e5);
        let accel_link2 = clamp(solution.z, -1.0e5, 1.0e5);
        (*state).float_1 = clamp((*state).float_1 + PENDULUM_TIMESTEP * accel_cart, -20.0, 20.0);
        (*state).float_3 = clamp((*state).float_3 + PENDULUM_TIMESTEP * accel_link1, -30.0, 30.0);
        (*state).float_5 = clamp((*state).float_5 + PENDULUM_TIMESTEP * accel_link2, -30.0, 30.0);
        (*state).float_0 = (*state).float_0 + PENDULUM_TIMESTEP * (*state).float_1;
        (*state).float_2 = double_pendulum_wrap_pi((*state).float_2 + PENDULUM_TIMESTEP * (*state).float_3);
        (*state).float_4 = double_pendulum_wrap_pi((*state).float_4 + PENDULUM_TIMESTEP * (*state).float_5);
    }
    (*state).int_0 = (*state).int_0 + 1;

    let out_of_bounds = ((*state).float_0 < -PENDULUM_POSITION_LIMIT) || ((*state).float_0 > PENDULUM_POSITION_LIMIT);
    let timed_out = ((*state).int_0 >= PENDULUM_MAX_STEPS);
    let episode_done = solver_failed || out_of_bounds || timed_out;

    var tip_height = 0.0;
    var is_stable_upright = false;
    let previous_best_height = (*state).float_6;
    if (!solver_failed) {
        tip_height = clamp(double_pendulum_tip_height((*state).float_2, (*state).float_4), 0.0, 1.0);
        let near_top = tip_height > 0.9;
        is_stable_upright = near_top
            && (abs((*state).float_3) < 1.5)
            && (abs((*state).float_5) < 1.5)
            && (abs((*state).float_1) < 1.0);
        if (near_top) { (*state).int_3 = (*state).int_3 + 1; }
        if (is_stable_upright) { (*state).int_1 = (*state).int_1 + 1; }
        else { (*state).int_1 = 0; }
        if ((*state).int_1 > (*state).int_2) { (*state).int_2 = (*state).int_1; }
        (*state).float_6 = max((*state).float_6, tip_height);
    }

    let step_reward = double_pendulum_compute_reward(
        tip_height,
        previous_best_height,
        is_stable_upright,
        solver_failed,
        action,
        previous_action,
    );
    (*state).float_7 = (*state).float_7 + step_reward;
    (*state).previous_action = action;
    rewards[environment_index] = step_reward;
    terminals[environment_index] = select(0.0, 1.0, episode_done);

    if (episode_done) {
        (*state).log_performance = (*state).log_performance + clamp((*state).float_6, 0.0, 1.0);
        (*state).log_score = (*state).log_score + (*state).float_7;
        (*state).log_length = (*state).log_length + f32((*state).int_0);
        (*state).log_count = (*state).log_count + 1.0;
        double_pendulum_reset_state(state);
    }
    double_pendulum_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    double_pendulum_reset_state(&state);
    double_pendulum_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    double_pendulum_step_environment(environment_index, &state, actions[environment_index]);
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
    draw_background(view_index, 0.03, 0.06, 0.09);

    let track_y = 0.56;
    draw_line(view_index, 0.06, track_y, 0.94, track_y, 0.18, 0.40, 0.48);

    let cart_x = 0.5 + clamp(state.float_0 / PENDULUM_POSITION_LIMIT, -1.0, 1.0) * 0.36;
    let link_length = 0.20;
    let joint1_x = cart_x + sin(state.float_2) * link_length;
    let joint1_y = track_y - cos(state.float_2) * link_length;
    let tip_x = joint1_x + sin(state.float_4) * link_length;
    let tip_y = joint1_y - cos(state.float_4) * link_length;

    draw_rect(view_index, cart_x - 0.055, track_y - 0.025, 0.11, 0.05, 0.20, 0.78, 0.88);
    draw_line(view_index, cart_x, track_y, joint1_x, joint1_y, 0.92, 0.78, 0.30);
    draw_line(view_index, joint1_x, joint1_y, tip_x, tip_y, 0.25, 0.95, 0.72);
    draw_circle(view_index, joint1_x, joint1_y, 0.020, 0.98, 0.86, 0.40);
    draw_circle(view_index, tip_x, tip_y, 0.024, 0.30, 1.0, 0.80);
}
