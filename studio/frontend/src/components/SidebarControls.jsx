import React from 'react';
import {
  Database,
  UploadCloud,
  Search,
  Check,
  Zap,
  Loader2,
  Sparkles,
  X,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Input } from '@/components/ui/input';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { Skeleton } from '@/components/ui/skeleton';
import MultiFormatDropzone from './MultiFormatDropzone.jsx';

const BIOME_DOT = {
  all: 'bg-sky-400',
  military: 'bg-amber-400',
  airport: 'bg-cyan-400',
  city: 'bg-indigo-400',
  vegetation: 'bg-emerald-400',
  water: 'bg-blue-400',
  mountain: 'bg-orange-400',
};

const BIOME_BADGE_STYLE = {
  military: 'border-amber-400/30 bg-amber-400/10 text-amber-200',
  airport: 'border-cyan-400/30 bg-cyan-400/10 text-cyan-200',
  city: 'border-indigo-400/30 bg-indigo-400/10 text-indigo-200',
  vegetation: 'border-emerald-400/30 bg-emerald-400/10 text-emerald-200',
  water: 'border-blue-400/30 bg-blue-400/10 text-blue-200',
  mountain: 'border-orange-400/30 bg-orange-400/10 text-orange-200',
};

export default function SidebarControls({
  inputMode,
  setInputMode,
  patches = [],
  categories = {},
  selectedCategory,
  setSelectedCategory,
  searchQuery,
  setSearchQuery,
  selectedSampleId,
  setSelectedSampleId,
  customFile,
  setCustomFile,
  customPath,
  setCustomPath,
  colorMode,
  setColorMode,
  onRunInference,
  isInferring,
  isLoadingPatches,
}) {
  const totalCount = Object.values(categories).reduce((acc, v) => acc + v, 0) || patches.length;

  const categoryList = [
    { id: 'all', label: 'All', count: totalCount },
    { id: 'military', label: 'Military', count: categories.military || 0 },
    { id: 'airport', label: 'Airport', count: categories.airport || 0 },
    { id: 'city', label: 'City', count: categories.city || 0 },
    { id: 'vegetation', label: 'Vegetation', count: categories.vegetation || 0 },
    { id: 'water', label: 'Water', count: categories.water || 0 },
    { id: 'mountain', label: 'Mountain', count: categories.mountain || 0 },
  ];

  const currentIdx = patches.findIndex(
    (p) => p.id === selectedSampleId || p.stem === selectedSampleId
  );

  const stepPatch = (delta) => {
    if (!patches.length) return;
    const base = currentIdx >= 0 ? currentIdx : 0;
    const nextIdx = (base + delta + patches.length) % patches.length;
    setSelectedSampleId(patches[nextIdx].id);
  };

  return (
    <aside className="w-[348px] shrink-0 liquid-glass rounded-2xl flex flex-col overflow-hidden">
      {/* Source Switcher */}
      <div className="p-3.5 pb-3 border-b border-slate-300/15">
        <Tabs value={inputMode} onValueChange={setInputMode} className="w-full">
          <TabsList className="grid w-full grid-cols-2">
            <TabsTrigger value="curated">
              <Database className="w-3.5 h-3.5 text-sky-300" />
              <span>Curated ({totalCount})</span>
            </TabsTrigger>
            <TabsTrigger value="custom">
              <UploadCloud className="w-3.5 h-3.5 text-teal-300" />
              <span>Custom File</span>
            </TabsTrigger>
          </TabsList>
        </Tabs>
      </div>

      {/* Main Content */}
      <div className="flex-1 min-h-0 flex flex-col p-3.5 gap-3.5 overflow-hidden">
        {inputMode === 'curated' ? (
          <div className="flex flex-col gap-3 min-h-0 flex-1">
            {/* Biome Filter */}
            <div className="flex flex-col gap-2 shrink-0">
              <div className="flex items-center justify-between text-[11px] font-mono">
                <span className="text-slate-300">Biome Filter</span>
                <div className="flex items-center gap-1.5">
                  <span className="text-sky-300/80 tabular-nums">
                    {patches.length} loaded
                  </span>
                  <div className="flex items-center gap-0.5">
                    <button
                      type="button"
                      onClick={() => stepPatch(-1)}
                      disabled={patches.length === 0}
                      className="w-5 h-5 rounded-md liquid-well flex items-center justify-center text-slate-300 hover:text-white hover:border-sky-400/45 disabled:opacity-35 transition-colors"
                      title="Previous granule"
                    >
                      <ChevronLeft className="w-3 h-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => stepPatch(1)}
                      disabled={patches.length === 0}
                      className="w-5 h-5 rounded-md liquid-well flex items-center justify-center text-slate-300 hover:text-white hover:border-sky-400/45 disabled:opacity-35 transition-colors"
                      title="Next granule"
                    >
                      <ChevronRight className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {categoryList.map((cat) => {
                  const active = selectedCategory === cat.id;
                  const dotClass = BIOME_DOT[cat.id] || 'bg-slate-400';
                  return (
                    <button
                      key={cat.id}
                      onClick={() => setSelectedCategory(cat.id)}
                      className={`px-2.5 py-1 rounded-full text-[10px] font-medium transition-all duration-150 flex items-center gap-1.5 ${
                        active
                          ? 'liquid-pill text-white font-semibold'
                          : 'liquid-well text-slate-300 hover:text-white hover:border-slate-300/35'
                      }`}
                    >
                      <span className={`w-1.5 h-1.5 rounded-full ${dotClass}`} />
                      <span>{cat.label}</span>
                      <span
                        className={`tabular-nums text-[9px] ${
                          active ? 'text-sky-200' : 'text-slate-400'
                        }`}
                      >
                        {cat.count}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Search Input */}
            <div className="relative shrink-0">
              <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400 pointer-events-none" />
              <Input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search granule or patch ID..."
                className="pl-8 pr-8 font-mono"
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => setSearchQuery('')}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white transition-colors"
                  title="Clear search"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            {/* Patch List */}
            <ScrollArea className="flex-1 min-h-0 scroll-fade-mask pr-1">
              <div className="flex flex-col gap-2 pb-3 pr-1">
                {isLoadingPatches ? (
                  Array.from({ length: 5 }).map((_, idx) => (
                    <div
                      key={idx}
                      className="p-2.5 rounded-xl liquid-well flex items-center gap-2.5"
                    >
                      <Skeleton className="w-11 h-11 rounded-lg shrink-0" />
                      <div className="flex-1 space-y-2">
                        <Skeleton className="h-3 w-3/4" />
                        <Skeleton className="h-2.5 w-1/2" />
                      </div>
                    </div>
                  ))
                ) : patches.length === 0 ? (
                  <div className="py-10 text-center text-xs text-slate-400 font-mono">
                    No matching granules found.
                  </div>
                ) : (
                  patches.map((p) => {
                    const isSelected = selectedSampleId === p.id || selectedSampleId === p.stem;
                    const catKey = (p.category || '').toLowerCase();
                    const catBadge =
                      BIOME_BADGE_STYLE[catKey] || 'border-slate-300/20 bg-slate-800/60 text-slate-200';
                    return (
                      <button
                        key={p.id}
                        onClick={() => setSelectedSampleId(p.id)}
                        className={`p-2 rounded-xl border text-left transition-all duration-150 flex items-center gap-2.5 ${
                          isSelected
                            ? 'border-sky-400/55 bg-gradient-to-r from-sky-400/14 via-teal-400/6 to-[#10151e] shadow-[inset_0_1px_0_rgba(186,230,253,0.22),0_6px_16px_-8px_rgba(0,0,0,0.85)]'
                            : 'liquid-well hover:bg-[#141a24] hover:border-slate-300/30'
                        }`}
                      >
                        <div className="w-11 h-11 rounded-lg bg-black border border-slate-300/25 overflow-hidden shrink-0 flex items-center justify-center">
                          {p.thumbnail ? (
                            <img src={p.thumbnail} alt={p.name} className="w-full h-full object-cover" />
                          ) : (
                            <span className="text-[9px] font-mono text-slate-400">NPY</span>
                          )}
                        </div>

                        <div className="flex-1 min-w-0">
                          <div className="text-xs font-medium text-white truncate flex items-center justify-between gap-1">
                            <span className="truncate">{p.name}</span>
                            {isSelected && (
                              <span className="w-4 h-4 rounded-full bg-gradient-to-br from-teal-300 to-sky-400 text-[#04131c] flex items-center justify-center shrink-0">
                                <Check className="w-2.5 h-2.5 stroke-[3]" />
                              </span>
                            )}
                          </div>
                          <div className="text-[10px] text-slate-400 font-mono truncate mt-0.5">
                            {p.id}
                          </div>
                          <div className="flex items-center gap-1.5 mt-1">
                            <span
                              className={`inline-flex items-center rounded-full border px-1.5 py-0 text-[9px] font-mono ${catBadge}`}
                            >
                              {p.category}
                            </span>
                            <span className="text-[9px] font-mono text-emerald-300/80">10m → 2.5m</span>
                          </div>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>
            </ScrollArea>
          </div>
        ) : (
          <div className="flex flex-col gap-3 flex-1 overflow-y-auto pr-1">
            <MultiFormatDropzone
              customFile={customFile}
              onFileSelected={(file, pathStr) => {
                if (file) {
                  setCustomFile(file);
                  setCustomPath(file.name);
                } else if (pathStr) {
                  setCustomFile(null);
                  setCustomPath(pathStr);
                } else {
                  setCustomFile(null);
                }
              }}
              customPath={customPath}
              setCustomPath={setCustomPath}
              onLoadTrigger={onRunInference}
            />

            <div className="rounded-xl liquid-well p-3 text-[11px] text-slate-300 leading-relaxed flex items-start gap-2">
              <Sparkles className="w-3.5 h-3.5 text-teal-300 shrink-0 mt-0.5" />
              <span>
                Seamless sliding-window tiling (128px window, 32px overlap) engages automatically for large scenes.
              </span>
            </div>
          </div>
        )}

        <Separator className="shrink-0 bg-gradient-to-r from-transparent via-slate-300/20 to-transparent" />

        {/* Spectral Composite Mode */}
        <div className="flex flex-col gap-2 shrink-0">
          <div className="flex items-center justify-between text-[11px] font-mono">
            <span className="text-slate-300">Spectral Composite</span>
            <span className={colorMode === 'nir' ? 'text-rose-300 font-medium' : 'text-sky-300 font-medium'}>
              {colorMode.toUpperCase()}
            </span>
          </div>
          <Tabs value={colorMode} onValueChange={setColorMode} className="w-full">
            <TabsList className="grid w-full grid-cols-2">
              <TabsTrigger value="rgb">
                <span className="w-1.5 h-1.5 rounded-full bg-sky-400" />
                <span>RGB True Color</span>
              </TabsTrigger>
              <TabsTrigger value="nir">
                <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
                <span>NIR False Color</span>
              </TabsTrigger>
            </TabsList>
          </Tabs>
        </div>
      </div>

      {/* Bottom Scale Strip + Primary CTA */}
      <div className="p-3.5 pt-3 border-t border-slate-300/15 bg-[#080b10]/95 flex flex-col gap-2.5 shrink-0">
        <div className="flex items-center justify-between text-[10px] font-mono px-0.5">
          <span className="text-slate-400">HAT-Light · FiLM 4.0×</span>
          <span className="text-emerald-300 font-medium">10m → 2.5m GSD</span>
        </div>

        <Button
          onClick={onRunInference}
          disabled={isInferring}
          size="lg"
          className="w-full rounded-xl"
        >
          {isInferring ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Synthesizing 4× SR...</span>
            </>
          ) : (
            <>
              <Zap className="w-3.5 h-3.5 fill-current" />
              <span>Run Super-Resolution</span>
            </>
          )}
        </Button>
      </div>
    </aside>
  );
}
