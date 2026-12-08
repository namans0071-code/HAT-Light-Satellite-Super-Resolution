import * as React from 'react';
import { cn } from '@/lib/utils';

const Input = React.forwardRef(({ className, type, ...props }, ref) => {
  return (
    <input
      type={type}
      className={cn(
        'flex h-9 w-full rounded-xl border border-white/[0.12] bg-[#0b0b0d] px-3 py-1.5 text-xs text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.04)] transition-all placeholder:text-white/40 focus-visible:outline-none focus-visible:border-white/35 focus-visible:bg-[#0f0f12] focus-visible:ring-1 focus-visible:ring-white/20 disabled:cursor-not-allowed disabled:opacity-45',
        className
      )}
      ref={ref}
      {...props}
    />
  );
});
Input.displayName = 'Input';

export { Input };
