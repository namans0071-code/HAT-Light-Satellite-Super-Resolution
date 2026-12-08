import React, { useState, useEffect } from 'react';
import { Download, CheckCircle2 } from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { inferenceService } from '../services/inferenceService.js';

export default function ExportModal({ isOpen, onClose, currentSample, scale = 4.0 }) {
  const defaultStem = (currentSample?.id || 'satellite_scene').replace(/\.[^/.]+$/, '');
  const [filename, setFilename] = useState(`${defaultStem}_sr_4x`);
  const [format, setFormat] = useState('tif');
  const [bitDepth, setBitDepth] = useState('16-bit');
  const [exportPath, setExportPath] = useState('./exports');
  const [isExporting, setIsExporting] = useState(false);
  const [successNotice, setSuccessNotice] = useState(null);
  const [errorNotice, setErrorNotice] = useState(null);

  useEffect(() => {
    if (isOpen) {
      const stem = (currentSample?.id || 'satellite_scene').replace(/\.[^/.]+$/, '');
      setFilename(`${stem}_sr_4x`);
      setSuccessNotice(null);
      setErrorNotice(null);
    }
  }, [isOpen, currentSample?.id]);

  const handleExport = async () => {
    setIsExporting(true);
    setSuccessNotice(null);
    setErrorNotice(null);
    try {
      const res = await inferenceService.exportSuperResolution({
        filename,
        format,
        scale,
        bitDepth,
        exportPath,
      });
      setSuccessNotice(`Saved ${res.filename} (${res.format}) to ${res.saved_path}`);
    } catch (e) {
      setErrorNotice(e.message || 'Export failed.');
    } finally {
      setIsExporting(false);
    }
  };

  return (
    <Dialog open={isOpen} onOpenChange={(open) => !open && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Download className="w-4 h-4 text-sky-300" />
            <span>Export Super-Resolved Output</span>
          </DialogTitle>
          <DialogDescription className="text-slate-400">
            Save 4× synthesized output with preserved radiometric precision.
          </DialogDescription>
        </DialogHeader>

        <div className="flex flex-col gap-4 text-xs pt-1">
          {/* Output Filename */}
          <div className="flex flex-col gap-1.5">
            <label className="text-[11px] font-mono text-slate-300">Output Filename</label>
            <Input
              type="text"
              value={filename}
              onChange={(e) => setFilename(e.target.value)}
              className="font-mono"
            />
          </div>

          {/* Target Format */}
          <div className="flex flex-col gap-1.5">
            <label className="text-[11px] font-mono text-slate-300">
              Target Format
            </label>
            <div className="grid grid-cols-4 gap-2">
              {[
                { id: 'tif', label: 'GeoTIFF' },
                { id: 'npy', label: 'NumPy' },
                { id: 'png', label: 'PNG' },
                { id: 'jpg', label: 'JPEG' },
              ].map((f) => {
                const active = format === f.id;
                return (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setFormat(f.id)}
                    className={`py-2.5 px-2 rounded-xl border text-xs font-mono transition-all flex flex-col items-center justify-center gap-0.5 ${
                      active
                        ? 'border-sky-400/60 bg-sky-400/14 text-white font-semibold shadow-[inset_0_1px_0_rgba(186,230,253,0.25)]'
                        : 'liquid-well text-slate-300 hover:text-white hover:border-slate-300/35'
                    }`}
                  >
                    <span>{f.label}</span>
                    <span className={`text-[9px] ${active ? 'text-sky-200' : 'text-slate-400'}`}>
                      .{f.id}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Radiometric Calibration */}
          <div className="flex flex-col gap-1.5">
            <label className="text-[11px] font-mono text-slate-300">Radiometric Calibration</label>
            <div className="grid grid-cols-2 gap-2">
              {[
                { id: '16-bit', title: '16-bit uint16', desc: 'Scientific BOA reflectance' },
                { id: '8-bit', title: '8-bit uint8', desc: 'Visual preview image' },
              ].map((opt) => {
                const active = bitDepth === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setBitDepth(opt.id)}
                    className={`p-2.5 rounded-xl border text-left transition-all ${
                      active
                        ? 'border-emerald-400/55 bg-emerald-400/12 text-white shadow-[inset_0_1px_0_rgba(167,243,208,0.22)]'
                        : 'liquid-well text-slate-300 hover:text-white hover:border-slate-300/35'
                    }`}
                  >
                    <div className={`font-medium ${active ? 'text-emerald-200' : 'text-white'}`}>
                      {opt.title}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">{opt.desc}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Destination Directory */}
          <div className="flex flex-col gap-1.5">
            <label className="text-[11px] font-mono text-slate-300">Destination Directory</label>
            <Input
              type="text"
              value={exportPath}
              onChange={(e) => setExportPath(e.target.value)}
              className="font-mono"
            />
          </div>

          {successNotice && (
            <div className="p-2.5 rounded-xl bg-emerald-400/12 border border-emerald-400/40 text-emerald-200 flex items-center gap-2 text-[11px]">
              <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-300" />
              <span className="truncate">{successNotice}</span>
            </div>
          )}

          {errorNotice && (
            <div className="p-2.5 rounded-xl bg-rose-500/12 border border-rose-400/40 text-rose-200 text-[11px]">
              {errorNotice}
            </div>
          )}
        </div>

        <DialogFooter>
          <Button type="button" variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button type="button" onClick={handleExport} disabled={isExporting}>
            <Download className="w-3.5 h-3.5" />
            <span>{isExporting ? 'Exporting...' : 'Save File'}</span>
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
