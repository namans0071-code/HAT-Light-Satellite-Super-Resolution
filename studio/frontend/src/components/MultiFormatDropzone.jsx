import React, { useState, useRef } from 'react';
import {
  UploadCloud,
  FolderOpen,
  CheckCircle2,
  X,
  HardDrive,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';

export default function MultiFormatDropzone({
  customFile,
  onFileSelected,
  customPath,
  setCustomPath,
  onLoadTrigger,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const supportedFormats = ['tif', 'npy', 'png', 'jpg', 'jp2'];

  const handleOpenFileDialog = (e) => {
    e?.preventDefault();
    e?.stopPropagation();
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
      fileInputRef.current.click();
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0];
      setCustomPath(file.name);
      onFileSelected(file, file.name);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      setCustomPath(file.name);
      onFileSelected(file, file.name);
    }
  };

  const formatFileSize = (bytes) => {
    if (!bytes) return '';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  const getFormatLabel = (filename = '') => {
    const ext = filename.split('.').pop()?.toLowerCase();
    if (ext === 'tif' || ext === 'tiff' || ext === 'geotiff') return 'GeoTIFF · 4-Band';
    if (ext === 'npy' || ext === 'npz') return 'NumPy Reflectance';
    if (ext === 'jp2') return 'JPEG 2000 · L2A';
    return `${(ext || 'IMG').toUpperCase()} Image`;
  };

  const handleLoadClick = () => {
    if (customFile) {
      if (onLoadTrigger) onLoadTrigger();
    } else if (customPath && customPath.trim()) {
      onFileSelected(null, customPath.trim());
      if (onLoadTrigger) onLoadTrigger();
    } else {
      handleOpenFileDialog();
    }
  };

  return (
    <div className="flex flex-col gap-3">
      <input
        type="file"
        ref={fileInputRef}
        accept=".tif,.tiff,.geotiff,.npy,.npz,.png,.jpg,.jpeg,.jp2,.bmp,.webp"
        onChange={handleFileChange}
        className="hidden"
      />

      {/* Drop Target */}
      <div
        onClick={handleOpenFileDialog}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`relative rounded-2xl border border-dashed p-5 transition-all duration-200 flex flex-col items-center justify-center text-center cursor-pointer group ${
          isDragging
            ? 'border-sky-400/70 bg-sky-400/12 scale-[0.99]'
            : customFile
              ? 'border-emerald-400/45 bg-emerald-400/8 hover:bg-emerald-400/12'
              : 'border-slate-300/25 bg-[#0c1017] hover:border-sky-400/50 hover:bg-[#111722]'
        }`}
      >
        {customFile ? (
          <div className="flex flex-col items-center gap-2 w-full">
            <div className="w-10 h-10 rounded-full bg-emerald-400/15 border border-emerald-400/40 flex items-center justify-center text-emerald-300 shadow-[inset_0_1px_0_rgba(167,243,208,0.25)]">
              <CheckCircle2 className="w-5 h-5" />
            </div>
            <div className="flex flex-col items-center max-w-full px-2">
              <div className="text-xs font-medium text-white truncate max-w-[260px]">
                {customFile.name}
              </div>
              <div className="flex items-center gap-2 mt-1.5">
                <Badge variant="default" className="font-mono text-[10px]">
                  {getFormatLabel(customFile.name)}
                </Badge>
                {customFile.size && (
                  <span className="text-[10px] font-mono text-slate-300 tabular-nums">
                    {formatFileSize(customFile.size)}
                  </span>
                )}
              </div>
            </div>
            <button
              type="button"
              onClick={handleOpenFileDialog}
              className="mt-1 text-[11px] text-sky-300 hover:text-sky-200 underline underline-offset-4 transition-colors"
            >
              Choose another file
            </button>
          </div>
        ) : (
          <>
            <div className="w-10 h-10 rounded-full bg-sky-400/12 border border-sky-400/35 flex items-center justify-center mb-2.5 text-sky-300 group-hover:scale-105 transition-transform shadow-[inset_0_1px_0_rgba(186,230,253,0.22)]">
              <UploadCloud className="w-4 h-4" />
            </div>
            <p className="text-xs font-medium text-white mb-1">
              Drop scene or click to browse
            </p>
            <p className="text-[11px] text-slate-300/80 leading-relaxed max-w-[240px]">
              Supports multi-band GeoTIFF, uint16 NumPy, JP2, PNG & JPEG.
            </p>
            <div className="flex flex-wrap gap-1.5 mt-3 justify-center">
              {supportedFormats.map((ext) => (
                <Badge key={ext} variant="outline" className="font-mono text-[10px] px-2 py-0 text-slate-200">
                  .{ext}
                </Badge>
              ))}
            </div>
          </>
        )}
      </div>

      {/* System Path / Picker */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center gap-1.5 text-[11px] font-mono text-slate-300">
          <HardDrive className="w-3 h-3 text-sky-300" />
          <span>File path or local browser</span>
        </div>
        <div className="flex items-center gap-1.5">
          <div className="relative flex-1">
            <Input
              type="text"
              value={customPath}
              onChange={(e) => setCustomPath(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleLoadClick();
              }}
              placeholder="D:/Scenes/sentinel2_tile.tif"
              className="font-mono pr-7"
            />
            {customPath && (
              <button
                type="button"
                onClick={() => {
                  setCustomPath('');
                  onFileSelected(null, '');
                }}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white transition-colors"
                title="Clear input"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={handleOpenFileDialog}
            className="h-9 px-2.5"
            title="Browse files"
          >
            <FolderOpen className="w-3.5 h-3.5 text-amber-300" />
          </Button>

          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={handleLoadClick}
            className="h-9 px-3 border-sky-400/35 text-sky-200 hover:text-white"
          >
            Load
          </Button>
        </div>
      </div>
    </div>
  );
}
