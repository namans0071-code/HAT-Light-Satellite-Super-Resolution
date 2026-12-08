import React, { useState, useEffect, useCallback } from 'react';
import { Loader2, Layers } from 'lucide-react';
import Header from './components/Header.jsx';
import SidebarControls from './components/SidebarControls.jsx';
import LinearComparisonSlider from './components/LinearComparisonSlider.jsx';
import DifferenceHeatmap from './components/DifferenceHeatmap.jsx';
import ExportModal from './components/ExportModal.jsx';
import { Badge } from '@/components/ui/badge';
import { inferenceService } from './services/inferenceService.js';

export default function App() {
  const [activeMode, setActiveMode] = useState('slider'); // 'slider' | 'sidebyside' | 'diff'
  const [inputMode, setInputMode] = useState('curated'); // 'curated' | 'custom'

  // Dataset state
  const [patches, setPatches] = useState([]);
  const [categories, setCategories] = useState({});
  const [selectedCategory, setSelectedCategory] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [isLoadingPatches, setIsLoadingPatches] = useState(true);

  // Sample & inference parameters
  const [selectedSampleId, setSelectedSampleId] = useState('patch_airport_001428.npy');
  const [customFile, setCustomFile] = useState(null);
  const [customPath, setCustomPath] = useState('');
  const scale = 4.0;
  const [colorMode, setColorMode] = useState('rgb');

  const [backendStatus, setBackendStatus] = useState(null);
  const [isInferring, setIsInferring] = useState(false);
  const [inferError, setInferError] = useState(null);
  const [result, setResult] = useState(null);
  const [isExportModalOpen, setIsExportModalOpen] = useState(false);

  // Cmd/Ctrl + E shortcut for Export
  useEffect(() => {
    const onKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'e') {
        e.preventDefault();
        setIsExportModalOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Load patches from backend
  const loadPatches = useCallback(async (cat, search) => {
    setIsLoadingPatches(true);
    const data = await inferenceService.getTestPatches(cat, search, 80);
    setPatches(data.patches || []);
    setCategories(data.categories || {});
    setIsLoadingPatches(false);
    return data.patches || [];
  }, []);

  // Initial load
  useEffect(() => {
    inferenceService.checkHealth().then(setBackendStatus);
    loadPatches('all', '').then((loaded) => {
      if (loaded.length > 0) {
        setSelectedSampleId(loaded[0].id);
      }
    });
  }, [loadPatches]);

  // Debounced filter/search fetch
  useEffect(() => {
    const timer = setTimeout(() => {
      loadPatches(selectedCategory, searchQuery);
    }, 150);
    return () => clearTimeout(timer);
  }, [selectedCategory, searchQuery, loadPatches]);

  // Execute inference
  const executeInference = useCallback(async () => {
    setIsInferring(true);
    setInferError(null);
    try {
      if (inputMode === 'custom') {
        if (customFile) {
          const res = await inferenceService.uploadAndInfer(customFile, 4.0, colorMode);
          setResult(res);
        } else if (customPath && customPath.trim()) {
          const res = await inferenceService.runInference({
            patchPath: customPath.trim(),
            scale: 4.0,
            colorMode,
          });
          setResult(res);
        }
      } else {
        const res = await inferenceService.runInference({
          patchPath: selectedSampleId,
          scale: 4.0,
          colorMode,
        });
        setResult(res);
      }
    } catch (e) {
      console.error('Inference error:', e);
      setInferError(e.message || 'Inference request failed.');
    } finally {
      setIsInferring(false);
    }
  }, [inputMode, customFile, customPath, selectedSampleId, colorMode]);

  // Auto-run inference when selection or composite mode changes
  useEffect(() => {
    if (inputMode === 'curated' && selectedSampleId) {
      executeInference();
    } else if (inputMode === 'custom' && (customFile || (customPath && customPath.trim()))) {
      executeInference();
    }
  }, [inputMode, selectedSampleId, customFile, customPath, colorMode, executeInference]);

  const currentSample =
    inputMode === 'custom' && (customFile || customPath)
      ? {
          id: customFile ? customFile.name : customPath,
          name: customFile ? customFile.name : customPath.split(/[\\/]/).pop() || customPath,
        }
      : patches.find((s) => s.id === selectedSampleId || s.stem === selectedSampleId) || {
          id: selectedSampleId || 'patch_airport_001428.npy',
          name: 'Selected Satellite Scene',
        };

  return (
    <div className="flex flex-col h-screen w-screen liquid-canvas text-slate-50 overflow-hidden p-3 gap-3">
      {/* Top Floating Header */}
      <Header
        backendStatus={backendStatus}
        onOpenExport={() => setIsExportModalOpen(true)}
        activeMode={activeMode}
        setActiveMode={setActiveMode}
      />

      {/* Main Workspace */}
      <div className="flex flex-1 min-h-0 gap-3 overflow-hidden">
        <SidebarControls
          inputMode={inputMode}
          setInputMode={setInputMode}
          patches={patches}
          categories={categories}
          selectedCategory={selectedCategory}
          setSelectedCategory={setSelectedCategory}
          searchQuery={searchQuery}
          setSearchQuery={setSearchQuery}
          selectedSampleId={selectedSampleId}
          setSelectedSampleId={setSelectedSampleId}
          customFile={customFile}
          setCustomFile={setCustomFile}
          customPath={customPath}
          setCustomPath={setCustomPath}
          colorMode={colorMode}
          setColorMode={setColorMode}
          onRunInference={executeInference}
          isInferring={isInferring}
          isLoadingPatches={isLoadingPatches}
        />

        {/* Center Viewport */}
        <main className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
          {inferError ? (
            <div className="w-full h-full liquid-glass rounded-2xl flex flex-col items-center justify-center gap-2 p-6 text-center">
              <span className="text-xs font-medium text-rose-300">Unable to run inference</span>
              <span className="text-xs text-slate-300 font-mono max-w-md">{inferError}</span>
            </div>
          ) : !result ? (
            <div className="w-full h-full liquid-glass rounded-2xl flex flex-col items-center justify-center gap-3 text-slate-200">
              {isInferring ? (
                <>
                  <Loader2 className="w-6 h-6 animate-spin text-sky-300" />
                  <span className="text-xs font-mono text-slate-300">
                    Loading HAT-Light Super-Resolution preview...
                  </span>
                </>
              ) : (
                <>
                  <Layers className="w-7 h-7 text-sky-300/60" />
                  <span className="text-xs font-mono text-slate-300">
                    Select a satellite granule or drop a scene to begin
                  </span>
                </>
              )}
            </div>
          ) : activeMode === 'diff' ? (
            <DifferenceHeatmap
              heatmapImage={result.images.differenceHeatmap}
              metrics={result.metrics}
            />
          ) : activeMode === 'sidebyside' ? (
            <div className="flex flex-col w-full h-full min-h-0 liquid-glass rounded-2xl overflow-hidden">
              {/* Shared Telemetry Bar */}
              <div className="h-12 border-b border-slate-300/15 bg-[#090d13]/95 px-4 flex items-center justify-between gap-4 shrink-0">
                <div className="flex items-center gap-3 text-[11px] font-mono tabular-nums">
                  <Badge variant="solid" className="px-2.5 py-0.5 text-[10px]">
                    4×
                  </Badge>
                  {result.metrics && (
                    <>
                      <div className="flex items-center gap-1.5">
                        <span className="text-slate-400">PSNR</span>
                        <span className="text-white font-semibold">{result.metrics.psnr} dB</span>
                      </div>
                      <span className="text-slate-600">•</span>
                      <div className="flex items-center gap-1.5">
                        <span className="text-slate-400">SSIM</span>
                        <span className="text-sky-200 font-semibold">{result.metrics.ssim}</span>
                      </div>
                      {result.metrics.psnrGain !== undefined && (
                        <>
                          <span className="text-slate-600">•</span>
                          <div className="flex items-center gap-1.5">
                            <span className="text-slate-400">Gain</span>
                            <span className="text-emerald-300 font-semibold">
                              +{result.metrics.psnrGain} dB
                            </span>
                          </div>
                        </>
                      )}
                    </>
                  )}
                </div>
                <span className="text-[11px] font-mono text-slate-300">
                  Side-by-Side Comparison ·{' '}
                  <span className={colorMode === 'nir' ? 'text-rose-300' : 'text-sky-300'}>
                    {colorMode.toUpperCase()}
                  </span>
                </span>
              </div>

              {/* Dual Framed Comparison */}
              <div className="grid grid-cols-2 gap-5 flex-1 min-h-0 p-5 bg-[#05070a]">
                <div className="flex flex-col min-h-0 gap-2.5">
                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-300 shrink-0 px-1">
                    <span>Native Sentinel-2 (10m)</span>
                    <Badge variant="outline" className="font-mono text-[10px]">
                      {result.metrics?.inputResolution || '128×128'}
                    </Badge>
                  </div>
                  <div
                    className="flex-1 min-h-0 w-full flex items-center justify-center"
                    style={{ containerType: 'size' }}
                  >
                    <div
                      className="rounded-2xl border border-slate-300/25 overflow-hidden bg-black shadow-[0_20px_50px_-14px_rgba(0,0,0,0.95)]"
                      style={{
                        width: 'min(100cqw, 100cqh)',
                        height: 'min(100cqw, 100cqh)',
                      }}
                    >
                      <img
                        src={result.images.lrInput || result.images.bicubic}
                        alt="Native Sentinel-2 Input"
                        className="w-full h-full object-contain"
                      />
                    </div>
                  </div>
                </div>

                <div className="flex flex-col min-h-0 gap-2.5">
                  <div className="flex items-center justify-between text-[11px] font-mono text-emerald-300 shrink-0 px-1">
                    <span className="flex items-center gap-2 font-medium">
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.85)]" />
                      HAT-Light SR (2.5m)
                    </span>
                    <Badge variant="default" className="font-mono text-[10px] border-emerald-400/35 bg-emerald-400/12 text-emerald-200">
                      {result.metrics?.outputResolution || '512×512'}
                    </Badge>
                  </div>
                  <div
                    className="flex-1 min-h-0 w-full flex items-center justify-center"
                    style={{ containerType: 'size' }}
                  >
                    <div
                      className="rounded-2xl border border-emerald-400/35 overflow-hidden bg-black shadow-[0_20px_50px_-14px_rgba(0,0,0,0.95)]"
                      style={{
                        width: 'min(100cqw, 100cqh)',
                        height: 'min(100cqw, 100cqh)',
                      }}
                    >
                      <img
                        src={result.images.superResolved}
                        alt="2.5m HAT-Light SR"
                        className="w-full h-full object-contain"
                      />
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <LinearComparisonSlider
              beforeImage={result.images.lrInput || result.images.bicubic}
              afterImage={result.images.superResolved}
              beforeLabel={`10m Native (${colorMode.toUpperCase()})`}
              afterLabel={`2.5m HAT-Light SR (${colorMode.toUpperCase()})`}
              metrics={result.metrics}
              scale={scale}
              isInferring={isInferring}
            />
          )}
        </main>
      </div>

      {/* Export Dialog */}
      <ExportModal
        isOpen={isExportModalOpen}
        onClose={() => setIsExportModalOpen(false)}
        currentSample={currentSample}
        scale={scale}
      />
    </div>
  );
}
