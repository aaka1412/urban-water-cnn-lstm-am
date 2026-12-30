import {Component, ElementRef, OnDestroy, effect, input, viewChild} from '@angular/core';
import { Chart, ChartConfiguration, registerables } from 'chart.js';

Chart.register(...registerables);

@Component({
  selector: 'd-chart',
  standalone: true,
  template: `<div class="d-chartbox" [style.height.px]="height()"><canvas #c role="img" [attr.aria-label]="label()"></canvas></div>`,
})
export class DChart implements OnDestroy {
  config = input.required<ChartConfiguration>();
  height = input(300);
  label = input('Chart');
  private canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('c');
  private inst: Chart | null = null;
  constructor() {
    effect(() => {
      const cfg = this.config();
      const el = this.canvas().nativeElement;
      this.inst?.destroy();
      this.inst = new Chart(el, cfg);
    });
  }
  ngOnDestroy() { this.inst?.destroy(); }
}
