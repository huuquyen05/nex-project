import type { ScreenPoint } from './types';

type ParticleKind = 'spark' | 'mote' | 'shard';

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  life: number;
  delay: number;
  angle: number;
  spin: number;
  color: string;
  kind: ParticleKind;
}

function mulberry32(seed: number): () => number {
  let value = seed;
  return () => {
    value |= 0;
    value = (value + 0x6d2b79f5) | 0;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function choose<T>(random: () => number, values: T[]): T {
  return values[Math.floor(random() * values.length)];
}

export class ParticleField {
  private particles: Particle[] = [];

  build(
    anchors: ScreenPoint[],
    width: number,
    height: number,
    seed = Date.now() % 100000,
  ): void {
    const random = mulberry32(seed);
    this.particles = [];

    const colors = ['#c9fbff', '#69e7f6', '#ffffff', '#ff8ca4', '#ffd36b'];
    for (let index = 0; index < 130; index += 1) {
      const anchor = anchors[Math.floor(random() * anchors.length)];
      const angle = random() * Math.PI * 2;
      const speed = 20 + random() * 150;
      const kind = random() < 0.68 ? 'spark' : 'mote';
      this.particles.push({
        x: anchor.x + (random() - 0.5) * 48,
        y: anchor.y + (random() - 0.5) * 36,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 42,
        size: 1.2 + random() * 2.8,
        life: 0.45 + random() * 1.3,
        delay: random() * 1.9,
        angle: random() * Math.PI * 2,
        spin: (random() - 0.5) * 7,
        color: choose(random, colors),
        kind,
      });
    }

    for (let index = 0; index < 28; index += 1) {
      const x = width * (0.25 + random() * 0.5);
      this.particles.push({
        x,
        y: -20 - random() * height * 0.4,
        vx: (random() - 0.5) * 10,
        vy: 90 + random() * 90,
        size: 1 + random() * 2.2,
        life: 1.4 + random() * 1.4,
        delay: 0.2 + random() * 1.8,
        angle: random() * Math.PI,
        spin: (random() - 0.5) * 2,
        color: random() < 0.55 ? '#b7f8ff' : '#ff9eb4',
        kind: 'shard',
      });
    }
  }

  draw(ctx: CanvasRenderingContext2D, elapsed: number): void {
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (const particle of this.particles) {
      const age = elapsed - particle.delay;
      if (age <= 0 || age >= particle.life) continue;

      const progress = age / particle.life;
      const x = particle.x + particle.vx * age;
      const y = particle.y + particle.vy * age + 58 * age * age;
      const alpha = Math.sin(progress * Math.PI) * 0.8;
      if (alpha <= 0) continue;

      ctx.globalAlpha = alpha;
      ctx.fillStyle = particle.color;
      ctx.strokeStyle = particle.color;

      if (particle.kind === 'spark') {
        const tailX = particle.vx * 0.035;
        const tailY = particle.vy * 0.035;
        ctx.lineWidth = particle.size * 0.75;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x - tailX, y - tailY);
        ctx.stroke();
      } else if (particle.kind === 'mote') {
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate(particle.angle + age * particle.spin);
        ctx.fillRect(-particle.size, -particle.size * 0.35, particle.size * 2, particle.size * 0.7);
        ctx.restore();
      } else {
        ctx.lineWidth = particle.size * 0.55;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + 1, y + particle.size * 5);
        ctx.stroke();
      }
    }
    ctx.restore();
  }
}
