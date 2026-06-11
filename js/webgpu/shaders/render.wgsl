// ============================================
// Шейдеры отрисовки: вершинный + фрагментный
// ============================================

struct VertexInput {
    @location(0) position: vec4<f32>,
    @location(1) vertexColor: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clipPosition: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
    @location(1) color: vec3<f32>,
};

struct CameraUniforms {
    viewProj: mat4x4<f32>,
    cameraPos: vec3<f32>,
    padding: f32,
};

@group(0) @binding(0) var<uniform> camera: CameraUniforms;

@vertex
fn vsMain(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let worldPos = input.position.xyz;
    out.clipPosition = camera.viewProj * vec4<f32>(worldPos, 1.0);
    out.worldPos = worldPos;
    out.color = input.vertexColor.rgb;

    return out;
}

@fragment
fn fsMain(in: VertexOutput) -> @location(0) vec4<f32> {
    let lightDir = normalize(vec3<f32>(0.5, 1.0, 0.3));

    let dx = dpdx(in.worldPos);
    let dy = dpdy(in.worldPos);
    let normal = normalize(cross(dy, dx));

    let NdotL = max(dot(normal, lightDir), 0.0);
    let ambient = 0.35;
    let diffuse = NdotL * 0.55;

    let litColor = in.color * (ambient + diffuse);

    return vec4<f32>(litColor, 0.9);
}
