export class ClothGrid {
    constructor(size = 32, spacing = 0.06) {
        this.size = size;           
        this.spacing = spacing;     
        this.vertexCount = size * size;
        this.triangleCount = (size - 1) * (size - 1) * 2;

        this.positions = new Float32Array(this.vertexCount * 4);  // x, y, z, масса
        this.prevPositions = new Float32Array(this.vertexCount * 4);
        this.velocities = new Float32Array(this.vertexCount * 4);
        this.constraints = [];  
        this.indices = new Uint32Array(this.triangleCount * 3);
        this.isFixed = new Uint32Array(this.vertexCount);  // 1 = закреплена
        this.isDriven = new Uint32Array(this.vertexCount); // 1 = управляемая

        this._generateGrid();
        this._generateConstraints();
        this._generateIndices();
        this._generateNeighborData();
    }

    _generateGrid() {
        const halfSize = (this.size - 1) * this.spacing * 0.5;

        for (let y = 0; y < this.size; y++) {
            for (let x = 0; x < this.size; x++) {
                const idx = (y * this.size + x) * 4;

                // Позиция
                this.positions[idx + 0] = x * this.spacing - halfSize;
                this.positions[idx + 1] = 0.0;
                this.positions[idx + 2] = y * this.spacing - halfSize;
                this.positions[idx + 3] = 1.0; // масса

                // Предыдущая позиция (для Verlet)
                this.prevPositions[idx + 0] = this.positions[idx + 0];
                this.prevPositions[idx + 1] = this.positions[idx + 1];
                this.prevPositions[idx + 2] = this.positions[idx + 2];
                this.prevPositions[idx + 3] = 1.0;

                // Скорость
                this.velocities[idx + 0] = 0;
                this.velocities[idx + 1] = 0;
                this.velocities[idx + 2] = 0;
                this.velocities[idx + 3] = 0;
            }
        }

        this.isFixed[0] = 1;
        this.isFixed[this.size - 1] = 1;
        this.isFixed[(this.size - 1) * this.size] = 1;
        this.isFixed[this.size * this.size - 1] = 1;

        const cx = Math.floor(this.size / 2);
        const cy = Math.floor(this.size / 2);
        this.drivenIndex = cy * this.size + cx;
        this.isDriven[this.drivenIndex] = 1;
    }

    _generateConstraints() {
        for (let y = 0; y < this.size; y++) {
            for (let x = 0; x < this.size; x++) {
                const i = y * this.size + x;

                if (x < this.size - 1) {
                    const j = y * this.size + (x + 1);
                    this.constraints.push({ i0: i, i1: j, restLength: this.spacing });
                }

                if (y < this.size - 1) {
                    const j = (y + 1) * this.size + x;
                    this.constraints.push({ i0: i, i1: j, restLength: this.spacing });
                }

                if (x < this.size - 1 && y < this.size - 1) {
                    const j = (y + 1) * this.size + (x + 1);
                    this.constraints.push({ i0: i, i1: j, restLength: this.spacing * Math.SQRT2 });
                }

                if (x > 0 && y < this.size - 1) {
                    const j = (y + 1) * this.size + (x - 1);
                    this.constraints.push({ i0: i, i1: j, restLength: this.spacing * Math.SQRT2 });
                }
            }
        }

        for (let y = 0; y < this.size; y++) {
            for (let x = 0; x < this.size; x++) {
                const i = y * this.size + x;

                if (x < this.size - 2) {
                    const j = y * this.size + (x + 2);
                    this.constraints.push({ i0: i, i1: j, restLength: this.spacing * 2 });
                }

                if (y < this.size - 2) {
                    const j = (y + 2) * this.size + x;
                    this.constraints.push({ i0: i, i1: j, restLength: this.spacing * 2 });
                }
            }
        }
    }

    _generateIndices() {
        let idx = 0;

        for (let y = 0; y < this.size - 1; y++) {
            for (let x = 0; x < this.size - 1; x++) {
                const i0 = y * this.size + x;
                const i1 = y * this.size + (x + 1);
                const i2 = (y + 1) * this.size + x;
                const i3 = (y + 1) * this.size + (x + 1);

                // Первый треугольник (верхний-левый) i0, i2, i1
                this.indices[idx++] = i0;
                this.indices[idx++] = i2;
                this.indices[idx++] = i1;

                // Второй треугольник (нижний-правый) i1, i2, i3
                this.indices[idx++] = i1;
                this.indices[idx++] = i2;
                this.indices[idx++] = i3;
            }
        }
    }

    _generateNeighborData() {
        const MAX_NEIGHBORS = 12;
        const floatsPerVertex = (1 + MAX_NEIGHBORS) * 4; 
        this.neighborData = new Float32Array(this.vertexCount * floatsPerVertex);
        this.neighborDataStride = floatsPerVertex;

        const neighbors = [];
        for (let i = 0; i < this.vertexCount; i++) {
            neighbors.push([]);
        }

        for (const c of this.constraints) {
            neighbors[c.i0].push({ idx: c.i1, restLength: c.restLength });
            neighbors[c.i1].push({ idx: c.i0, restLength: c.restLength });
        }

        for (let i = 0; i < this.vertexCount; i++) {
            const base = i * floatsPerVertex;
            const nList = neighbors[i];
            const count = Math.min(nList.length, MAX_NEIGHBORS);

            this.neighborData[base + 0] = count;
            this.neighborData[base + 1] = 0;
            this.neighborData[base + 2] = 0;
            this.neighborData[base + 3] = 0;

            for (let n = 0; n < count; n++) {
                const offset = base + (n + 1) * 4;
                this.neighborData[offset + 0] = nList[n].idx;
                this.neighborData[offset + 1] = nList[n].restLength;
                this.neighborData[offset + 2] = 0;
                this.neighborData[offset + 3] = 0;
            }

            for (let n = count; n < MAX_NEIGHBORS; n++) {
                const offset = base + (n + 1) * 4;
                this.neighborData[offset + 0] = -1;
                this.neighborData[offset + 1] = 0;
                this.neighborData[offset + 2] = 0;
                this.neighborData[offset + 3] = 0;
            }
        }
    }

    generateWireframeIndices() {
        const edgeSet = new Set();
        const lines = [];

        function addEdge(a, b) {
            const key = a < b ? `${a},${b}` : `${b},${a}`;
            if (!edgeSet.has(key)) {
                edgeSet.add(key);
                lines.push(a, b);
            }
        }

        for (let y = 0; y < this.size - 1; y++) {
            for (let x = 0; x < this.size - 1; x++) {
                const i0 = y * this.size + x;
                const i1 = y * this.size + (x + 1);
                const i2 = (y + 1) * this.size + x;
                const i3 = (y + 1) * this.size + (x + 1);

                // Треугольник 1: i0, i2, i1
                addEdge(i0, i2);
                addEdge(i2, i1);
                addEdge(i1, i0);

                // Треугольник 2: i1, i2, i3
                addEdge(i1, i2);
                addEdge(i2, i3);
                addEdge(i3, i1);
            }
        }

        this.wireframeIndices = new Uint32Array(lines);
        this.wireframeIndexCount = lines.length;
    }

    getDrivenIndex() {
        return this.drivenIndex;
    }
}
