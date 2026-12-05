const WIDTH = 720;
const HEIGHT = 160;
const PADDING = { top: 20, right: 16, bottom: 18, left: 16 };

export class LatencyChart {
  private readonly ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    canvas.width = WIDTH;
    canvas.height = HEIGHT;
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Could not create a latency chart context.');
    this.ctx = context;
  }

  draw(values: number[]): void {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, WIDTH, HEIGHT);
    ctx.fillStyle = 'rgba(3, 8, 13, 0.46)';
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    const plotWidth = WIDTH - PADDING.left - PADDING.right;
    const plotHeight = HEIGHT - PADDING.top - PADDING.bottom;
    const maxValue = Math.max(40, ...values) * 1.1;
    const yFor = (value: number) =>
      PADDING.top + plotHeight - (Math.min(value, maxValue) / maxValue) * plotHeight;
    const xFor = (index: number) =>
      PADDING.left +
      (values.length <= 1 ? plotWidth : (index / (values.length - 1)) * plotWidth);

    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;

    for (const budget of [16.7, 33.3]) {
      if (budget > maxValue) continue;
      const y = yFor(budget);
      ctx.strokeStyle = 'rgba(155, 228, 240, 0.12)';
      ctx.setLineDash([3, 6]);
      ctx.beginPath();
      ctx.moveTo(PADDING.left, y);
      ctx.lineTo(WIDTH - PADDING.right, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(130, 153, 165, 0.7)';
      ctx.fillText(`${budget.toFixed(0)} ms`, WIDTH - PADDING.right, y - 7);
    }

    ctx.strokeStyle = 'rgba(155, 228, 240, 0.08)';
    ctx.beginPath();
    ctx.moveTo(PADDING.left, HEIGHT - PADDING.bottom);
    ctx.lineTo(WIDTH - PADDING.right, HEIGHT - PADDING.bottom);
    ctx.stroke();

    if (values.length === 0) {
      ctx.fillStyle = 'rgba(130, 153, 165, 0.75)';
      ctx.textAlign = 'center';
      ctx.fillText('WAITING FOR INFERENCE', WIDTH / 2, HEIGHT / 2);
      return;
    }

    const gradient = ctx.createLinearGradient(0, PADDING.top, 0, HEIGHT - PADDING.bottom);
    gradient.addColorStop(0, 'rgba(105, 231, 246, 0.24)');
    gradient.addColorStop(1, 'rgba(105, 231, 246, 0)');

    ctx.beginPath();
    values.forEach((value, index) => {
      const x = xFor(index);
      const y = yFor(value);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineTo(WIDTH - PADDING.right, HEIGHT - PADDING.bottom);
    ctx.lineTo(PADDING.left, HEIGHT - PADDING.bottom);
    ctx.closePath();
    ctx.fillStyle = gradient;
    ctx.fill();

    ctx.beginPath();
    values.forEach((value, index) => {
      const x = xFor(index);
      const y = yFor(value);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#69e7f6';
    ctx.lineWidth = 1.8;
    ctx.lineJoin = 'round';
    ctx.stroke();

    ctx.fillStyle = '#f2fbff';
    ctx.beginPath();
    ctx.arc(
      xFor(values.length - 1),
      yFor(values[values.length - 1]),
      2.8,
      0,
      Math.PI * 2,
    );
    ctx.fill();
  }
}
