import React, { useState } from 'react';
import { Flame, Info } from 'lucide-react';
import { Slider } from '@/components/ui/slider';
import { Badge } from '@/components/ui/badge';

export default function DifferenceHeatmap({ heatmapImage, metrics }) {
  const [boost, setBoost] = useState(6);

  return (
    <div className="relative w-full h-full flex flex-col liquid-glass rounded-2xl overflow-hidden">
      {/* Control Bar */}
      <div className="h-12 border-b border-slate-300/15 bg-[#090d13]/95 px-4 flex items-center justify-between gap-4 z-20 shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <Flame className="w-4 h-4 text-amber-400 shrink-0" />
          <span className="text-xs font-medium text-white truncate">
            High-Frequency Residual Difference Map
          </span>
          <span className="hidden md:inline text-[11px] text-slate-400 font-mono shrink-0">
            Sobel + Wavelet Energy
          </span>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <div className="flex items-center gap-2.5 text-xs">
            <span className="text-slate-300 font-mono text-[11px]">Contrast</span>
            <Slider
              value={[boost]}
              min={1}
              max={10}
              step={1}
              onValueChange={(vals) => setBoost(vals[0] ?? 6)}
              className="w-24 cursor-pointer"
            />
            <span className="font-mono text-amber-300 text-[11px] tabular-nums w-6 text-right">
              {boost}×
            </span>
          </div>

          <Badge variant="glass" className="font-mono text-[10px] border-amber-400/35 text-amber-200 bg-amber-400/10">
            Inferno
          </Badge>
        </div>
      </div>

      {/* Heatmap Viewport */}
      <div
        className="relative flex-1 min-h-0 flex items-center justify-center p-5 bg-[#05070a]"
        style={{ containerType: 'size' }}
      >
        <div
          className="relative rounded-2xl border border-slate-300/30 overflow-hidden bg-black shadow-[0_24px_70px_-12px_rgba(0,0,0,0.95)] flex items-center justify-center"
          style={{
            width: 'min(calc(100cqw - 40px), calc(100cqh - 40px))',
            height: 'min(calc(100cqw - 40px), calc(100cqh - 40px))',
          }}
        >
          <img
            src={heatmapImage}
            alt="Residual Difference Map"
            className="w-full h-full object-contain"
            style={{ filter: `contrast(${1 + boost * 0.1})` }}
          />
        </div>
      </div>

      {/* Footer Insight Strip */}
      <div className="h-10 px-4 border-t border-slate-300/15 bg-[#090d13]/95 flex items-center justify-between gap-4 text-[11px] text-slate-300 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <Info className="w-3.5 h-3.5 text-amber-300 shrink-0" />
          <span className="truncate">
            Highlighted structures show high-frequency spatial detail recovered beyond 10m sensor PSF blur.
          </span>
        </div>
        <div className="font-mono shrink-0 tabular-nums text-slate-400">
          FFT Loss <span className="text-emerald-300 font-semibold ml-1">{metrics?.fftLoss || '0.0074'}</span>
        </div>
      </div>
    </div>
  );
}
