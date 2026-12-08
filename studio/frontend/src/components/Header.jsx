import React from 'react';
import { Layers, SlidersHorizontal, Columns2, Flame, ArrowUpRight, Command } from 'lucide-react';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip';

function formatCompactDevice(name = '') {
  if (!name) return 'Compute Ready';
  return name
    .replace(/^NVIDIA\s+GeForce\s+/i, '')
    .replace(/\s+Laptop\s+GPU$/i, '')
    .trim();
}

export default function Header({ backendStatus, onOpenExport, activeMode, setActiveMode }) {
  const isConnected = Boolean(backendStatus?.connected);
  const fullDeviceName =
    backendStatus?.data?.device_name || (isConnected ? 'Compute Ready' : 'Connecting...');
  const compactDeviceName = isConnected ? formatCompactDevice(fullDeviceName) : 'Connecting...';

  return (
    <TooltipProvider delayDuration={200}>
      <header className="h-14 shrink-0 liquid-glass rounded-2xl px-4 flex items-center justify-between gap-3 z-30">
        {/* Brand Identity */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-teal-400/25 via-sky-400/15 to-[#0d121a] border border-sky-400/40 shadow-[inset_0_1px_0_rgba(186,230,253,0.3)] flex items-center justify-center shrink-0">
            <Layers className="w-4 h-4 text-sky-300" />
          </div>
          <div className="flex items-baseline gap-2 min-w-0">
            <span className="font-semibold text-sm tracking-tight text-white-gradient">
              HAT-Light
            </span>
            <span className="text-[11px] font-mono text-sky-300/80">4×</span>
            <span className="hidden xl:inline-block text-slate-500/70 text-xs">/</span>
            <span className="hidden xl:inline-block text-xs text-slate-300/80 truncate">
              Satellite Super-Resolution Studio
            </span>
          </div>

          <Tooltip>
            <TooltipTrigger asChild>
              <Badge variant="glass" className="hidden md:inline-flex ml-1 py-1 px-2.5 cursor-default">
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                    isConnected
                      ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]'
                      : 'border border-amber-400/70'
                  }`}
                />
                <span className="font-mono text-[10px] text-slate-200 whitespace-nowrap">
                  {compactDeviceName}
                </span>
              </Badge>
            </TooltipTrigger>
            <TooltipContent>{fullDeviceName}</TooltipContent>
          </Tooltip>
        </div>

        {/* Center Segmented Mode Switcher */}
        <Tabs value={activeMode} onValueChange={setActiveMode} className="shrink-0">
          <TabsList>
            <TabsTrigger value="slider">
              <SlidersHorizontal className="w-3.5 h-3.5 text-sky-300" />
              <span>Split Slider</span>
            </TabsTrigger>
            <TabsTrigger value="sidebyside">
              <Columns2 className="w-3.5 h-3.5 text-teal-300" />
              <span>Side-by-Side</span>
            </TabsTrigger>
            <TabsTrigger value="diff">
              <Flame className="w-3.5 h-3.5 text-amber-400" />
              <span>Residual Map</span>
            </TabsTrigger>
          </TabsList>
        </Tabs>

        {/* Right Action */}
        <div className="flex items-center shrink-0">
          <Button
            onClick={onOpenExport}
            variant="outline"
            size="sm"
            className="rounded-full px-3.5 h-8 gap-2 border-sky-400/35 bg-sky-400/10 hover:bg-sky-400/20 hover:border-sky-300/60 text-sky-50"
          >
            <span>Export</span>
            <ArrowUpRight className="w-3.5 h-3.5 text-sky-300" />
            <kbd className="hidden sm:inline-flex items-center gap-0.5 px-1.5 py-0.5 text-[10px] font-mono leading-none rounded-md bg-[#070b10]/80 border border-sky-300/25 text-sky-200">
              <Command className="w-2.5 h-2.5" />
              <span>E</span>
            </kbd>
          </Button>
        </div>
      </header>
    </TooltipProvider>
  );
}
