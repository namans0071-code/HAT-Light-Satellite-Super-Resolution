import * as React from 'react';
import { cn } from '@/lib/utils';

const Input = React.forwardRef(({ className, type, ...props }, ref) => {
  return (
    <input
      type={type}
      className={cn(
        'flex h-9 w-full rounded-xl border border-slate-300/20 bg-[#0b0f15] px-3 py-1.5 text-xs text-slate-100 shadow-[inset_0_1px_0_rgba(255,255,255,0.05)] transition-all placeholder:text-slate-400/70 focus-visible:outline-none focus-visible:border-sky-400/55 focus-visible:bg-[#0f141c] focus-visible:ring-1 focus-visible:ring-sky-400/25 disabled:cursor-not-allowed disabled:opacity-45',
        className
      )}
      ref={ref}
      {...props}
    />
  );
});
Input.displayName = 'Input';

export { Input };
