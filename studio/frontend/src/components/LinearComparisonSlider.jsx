import React, { useState, useRef, useEffect, useCallback } from 'react';
import { ZoomIn, ZoomOut, RotateCcw, MoveHorizontal, Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip';

export default function LinearComparisonSlider({
  beforeImage,
  afterImage,
  beforeLabel = '10m Native Input',
  afterLabel = '2.5m HAT-Light SR',
  metrics = null,
  scale = 4.0,
  isInferring = false,
}) {
  const [sliderPos, setSliderPos] = useState(50);
  const [isDragging, setIsDragging] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);

  const imageWrapperRef = useRef(null);
  const panStartRef = useRef({ x: 0, y: 0 });
  const rafRef = useRef(null);

  const updateSliderPosition = useCallback((clientX) => {
    if (!imageWrapperRef.current) return;
    const rect = imageWrapperRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const x = clientX - rect.left;
    const pct = Math.max(0, Math.min(100, (x / rect.width) * 100));
    setSliderPos(pct);
  }, []);

  const handlePointerDown = (e) => {
    if (zoom <= 1 || e.target.closest('.slider-handle') || e.target.closest('.slider-touch-area')) {
      setIsDragging(true);
      updateSliderPosition(e.clientX);
    } else if (zoom > 1) {
      setIsPanning(true);
      panStartRef.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
    }
  };

  const handleWheel = (e) => {
    if (e.ctrlKey || Math.abs(e.deltaY) > 0) {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.25 : -0.25;
      setZoom((z) => {
        const next = Math.max(1, Math.min(6, +(z + delta).toFixed(2)));
        if (next === 1) setPan({ x: 0, y: 0 });
        return next;
      });
    }
  };

  useEffect(() => {
    const onPointerMove = (e) => {
      if (isDragging) {
        if (rafRef.current) cancelAnimationFrame(rafRef.current);
        rafRef.current = requestAnimationFrame(() => {
          updateSliderPosition(e.clientX);
        });
      } else if (isPanning && zoom > 1) {
        setPan({
          x: e.clientX - panStartRef.current.x,
          y: e.clientY - panStartRef.current.y,
        });
      }
    };

    const onPointerUp = () => {
      setIsDragging(false);
      setIsPanning(false);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };

    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    return () => {
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [isDragging, isPanning, zoom, updateSliderPosition]);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setSliderPos(50);
  };

  return (
    <TooltipProvider delayDuration={200}>
      <div className="relative w-full h-full flex flex-col liquid-glass rounded-2xl overflow-hidden select-none">
        {/* Top Telemetry & Zoom Bar */}
        <div className="h-12 border-b border-slate-300/15 bg-[#090d13]/95 px-4 flex items-center justify-between gap-4 z-20 shrink-0">
          <div className="flex items-center gap-3 text-[11px] font-mono tabular-nums overflow-x-auto">
            <Badge variant="solid" className="px-2.5 py-0.5 text-[10px]">
              {scale.toFixed(0)}×
            </Badge>
            {metrics && (
              <>
                <div className="flex items-center gap-1.5">
                  <span className="text-slate-400">PSNR</span>
                  <span className="text-white font-semibold">{metrics.psnr} dB</span>
                </div>
                <span className="text-slate-600">•</span>
                <div className="flex items-center gap-1.5">
                  <span className="text-slate-400">SSIM</span>
                  <span className="text-sky-200 font-semibold">{metrics.ssim}</span>
                </div>
                {metrics.psnrGain !== undefined && (
                  <>
                    <span className="text-slate-600">•</span>
                    <div className="flex items-center gap-1.5">
                      <span className="text-slate-400">Gain</span>
                      <span className="text-emerald-300 font-semibold">+{metrics.psnrGain} dB</span>
                    </div>
                  </>
                )}
                {metrics.latencyMs !== undefined && (
                  <>
                    <span className="hidden xl:inline text-slate-600">•</span>
                    <div className="hidden xl:flex items-center gap-1.5">
                      <span className="text-slate-400">Latency</span>
                      <span className="text-slate-200">{metrics.latencyMs} ms</span>
                    </div>
                  </>
                )}
                {metrics.outputResolution && (
                  <>
                    <span className="hidden 2xl:inline text-slate-600">•</span>
                    <span className="hidden 2xl:inline text-teal-200/85">
                      {metrics.outputResolution}
                    </span>
                  </>
                )}
              </>
            )}
          </div>

          {/* Zoom Controls */}
          <div className="flex items-center gap-1 shrink-0 rounded-full liquid-well px-1.5 py-0.5">
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-6 w-6 rounded-full"
                  onClick={() =>
                    setZoom((z) => {
                      const next = Math.max(1, +(z - 0.5).toFixed(1));
                      if (next === 1) setPan({ x: 0, y: 0 });
                      return next;
                    })
                  }
                >
                  <ZoomOut className="w-3.5 h-3.5" />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Zoom Out</TooltipContent>
            </Tooltip>

            <span className="text-[11px] font-mono text-sky-200 tabular-nums min-w-[38px] text-center">
              {zoom.toFixed(1)}×
            </span>

            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-6 w-6 rounded-full"
                  onClick={() => setZoom((z) => Math.min(6, +(z + 0.5).toFixed(1)))}
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Zoom In</TooltipContent>
            </Tooltip>

            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-6 w-6 rounded-full"
                  onClick={resetView}
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Reset View</TooltipContent>
            </Tooltip>
          </div>
        </div>

        {/* Tightly Framed Image Canvas */}
        <div
          onWheel={handleWheel}
          className="relative flex-1 min-h-0 overflow-hidden flex items-center justify-center p-5 bg-[#05070a]"
          style={{
            cursor: zoom > 1 ? (isPanning ? 'grabbing' : 'grab') : 'default',
            containerType: 'size',
          }}
        >
          {/* Exact 1:1 Square Frame Hugging the Satellite Image */}
          <div
            ref={imageWrapperRef}
            onPointerDown={handlePointerDown}
            className={`relative rounded-2xl border border-slate-300/30 overflow-hidden bg-black shadow-[0_24px_70px_-12px_rgba(0,0,0,0.95),0_0_0_1px_rgba(56,189,248,0.12)] ${
              isDragging ? 'cursor-ew-resize select-none' : ''
            }`}
            style={{
              width: 'min(calc(100cqw - 40px), calc(100cqh - 40px))',
              height: 'min(calc(100cqw - 40px), calc(100cqh - 40px))',
              transform: `scale(${zoom}) translate(${pan.x / zoom}px, ${pan.y / zoom}px)`,
              transformOrigin: 'center center',
            }}
          >
            {/* Super-Resolved Layer */}
            <img
              src={afterImage}
              alt={afterLabel}
              draggable={false}
              className="absolute inset-0 w-full h-full object-cover pointer-events-none select-none"
            />

            {/* Clipped Input Layer */}
            <div
              className="absolute inset-0 overflow-hidden pointer-events-none select-none"
              style={{
                clipPath: `polygon(0 0, ${sliderPos}% 0, ${sliderPos}% 100%, 0 100%)`,
              }}
            >
              <img
                src={beforeImage}
                alt={beforeLabel}
                draggable={false}
                className="absolute inset-0 w-full h-full object-cover pointer-events-none select-none"
              />
            </div>

            {/* Specular Divider & Frosted Orbital Handle */}
            <div
              className="absolute top-0 bottom-0 z-10 slider-handle cursor-ew-resize select-none pointer-events-auto"
              style={{
                left: `${sliderPos}%`,
                transform: 'translateX(-50%)',
              }}
            >
              <div className="absolute inset-y-0 -left-4 -right-4 slider-touch-area" />

              <div className="absolute inset-y-0 left-1/2 -translate-x-1/2 w-[1.5px] bg-gradient-to-b from-sky-300/60 via-white to-teal-300/60 shadow-[0_0_10px_rgba(56,189,248,0.55)]" />

              <div className="absolute top-1/2 left-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 rounded-full liquid-glass-elevated border-sky-300/45 flex items-center justify-center hover:scale-110 active:scale-95 transition-transform text-sky-300">
                <MoveHorizontal className="w-4 h-4" />
              </div>
            </div>
          </div>

          {/* Subtle Inference Overlay */}
          {isInferring && (
            <div className="absolute inset-0 z-30 bg-black/50 backdrop-blur-sm flex items-center justify-center pointer-events-none">
              <div className="liquid-glass-elevated rounded-full px-4 py-2 flex items-center gap-2.5 text-xs text-sky-100">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-sky-300" />
                <span>Synthesizing 4× output...</span>
              </div>
            </div>
          )}
        </div>

        {/* Crisp Bottom Legend Bar */}
        <div className="h-10 border-t border-slate-300/15 bg-[#090d13]/95 px-4 flex items-center justify-between gap-4 text-[11px] font-mono shrink-0">
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-2 h-2 rounded-full border border-slate-400" />
            <span>{beforeLabel}</span>
          </div>
          <span className="text-[10px] text-slate-500 hidden sm:inline">
            Drag divider to compare · Scroll to zoom
          </span>
          <div className="flex items-center gap-2 text-emerald-300 font-medium">
            <span className="w-2 h-2 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.85)]" />
            <span>{afterLabel}</span>
          </div>
        </div>
      </div>
    </TooltipProvider>
  );
}
