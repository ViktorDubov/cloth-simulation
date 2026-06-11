// ============================================
// Compute-шейдер: Position Based Dynamics (PBD)
// Решатель vertex-centric
// ============================================

struct Uniforms {
    dt: f32,
    invDt: f32,
    gravityEnabled: f32,
    solverIterations: f32,
    vertexCount: f32,
    constraintCount: f32,
    time: f32,
    neighborStride: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> positionsIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> positionsOut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> velocities: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> neighborData: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> isFixed: array<u32>;
@group(0) @binding(6) var<storage, read> isDriven: array<u32>;
@group(0) @binding(7) var<storage, read_write> prevPositions: array<vec4<f32>>;

const GRAVITY: vec3<f32> = vec3<f32>(0.0, -9.81, 0.0);
const DAMPING: f32 = 0.995;
const DRIVEN_AMP: f32 = 0.05;
const DRIVEN_FREQ: f32 = 3.0;
const DRIVEN_BASE_Y: f32 = 0.0;
const MAX_NEIGHBORS: i32 = 12;

@compute @workgroup_size(256)
fn predictPositions(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= u32(uniforms.vertexCount)) { return; }

    prevPositions[idx] = positionsIn[idx];

    if (isFixed[idx] == 1u || isDriven[idx] == 1u) {
        positionsOut[idx] = positionsIn[idx];
        velocities[idx] = vec4<f32>(0.0, 0.0, 0.0, positionsIn[idx].w);
        return;
    }

    var pos = positionsIn[idx].xyz;
    var vel = velocities[idx].xyz;
    var mass = positionsIn[idx].w;

    if (uniforms.gravityEnabled > 0.5) {
        vel = vel + GRAVITY * uniforms.dt;
    }

    vel = vel * DAMPING;
    pos = pos + vel * uniforms.dt;

    positionsOut[idx] = vec4<f32>(pos, mass);
    velocities[idx] = vec4<f32>(vel, mass);
}

@compute @workgroup_size(256)
fn solveConstraints(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= u32(uniforms.vertexCount)) { return; }

    if (isFixed[idx] == 1u || isDriven[idx] == 1u) {
        positionsOut[idx] = positionsIn[idx];
        return;
    }

    var pos = positionsIn[idx].xyz;
    var mass = positionsIn[idx].w;

    let stride = i32(uniforms.neighborStride);
    let base = i32(idx) * stride / 4;

    let countVec = neighborData[base];
    let neighborCount = i32(countVec.x);

    var correctionSum = vec3<f32>(0.0, 0.0, 0.0);
    var validNeighbors = 0.0;

    for (var n: i32 = 0; n < neighborCount && n < MAX_NEIGHBORS; n = n + 1) {
        let neighborVec = neighborData[base + 1 + n];
        let nIdx = u32(neighborVec.x);
        let restLength = neighborVec.y;

        if (nIdx >= u32(uniforms.vertexCount)) {
            continue;
        }

        let nPos = positionsIn[nIdx].xyz;
        let diff = nPos - pos;
        let dist = length(diff);

        if (dist < 0.0001) {
            continue;
        }

        let nFixed = isFixed[nIdx];
        let nDriven = isDriven[nIdx];
        let nWeight = select(1.0 / positionsIn[nIdx].w, 0.0, nFixed == 1u || nDriven == 1u);
        let selfWeight = 1.0 / mass;
        let wSum = selfWeight + nWeight;

        if (wSum < 0.0001) {
            continue;
        }

        let correction = (dist - restLength) / dist;
        let delta = diff * (correction / wSum) * selfWeight;

        correctionSum = correctionSum + delta;
        validNeighbors = validNeighbors + 1.0;
    }

    if (validNeighbors > 0.0) {
        pos = pos + correctionSum / validNeighbors;
    }

    positionsOut[idx] = vec4<f32>(pos, mass);
}

@compute @workgroup_size(256)
fn updateVelocities(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= u32(uniforms.vertexCount)) { return; }

    if (isFixed[idx] == 1u || isDriven[idx] == 1u) {
        return;
    }

    let newPos = positionsIn[idx].xyz;
    let oldPos = prevPositions[idx].xyz;
    let mass = positionsIn[idx].w;

    let newVel = (newPos - oldPos) * uniforms.invDt;
    velocities[idx] = vec4<f32>(newVel, mass);
}

@compute @workgroup_size(256)
fn applyDriven(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= u32(uniforms.vertexCount)) { return; }

    if (isDriven[idx] == 1u) {
        let yOffset = DRIVEN_AMP * sin(uniforms.time * DRIVEN_FREQ);
        var pos = positionsIn[idx];
        pos.y = DRIVEN_BASE_Y + yOffset;
        positionsOut[idx] = pos;
        velocities[idx] = vec4<f32>(
            0.0,
            DRIVEN_AMP * DRIVEN_FREQ * cos(uniforms.time * DRIVEN_FREQ),
            0.0,
            pos.w
        );
    } else {
        positionsOut[idx] = positionsIn[idx];
    }
}
