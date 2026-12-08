import * as React from 'react';
import { cn } from '@/lib/utils';

const Input = React.forwardRef(({ className, type, ...props }, ref) => {
  return (
    <input
      type={type}
      className={cn(
        'flex h-9 w-full rounded-xl border border-white/18 bg-white/[0.06] px-3 py-1.5 text-xs text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.1)] transition-all placeholder:text-white/45 focus-visible:outline-none focus-visible:border-white/45 focus-visible:bg-white/[0.09] focus-visible:ring-1 focus-visible:ring-white/25 disabled:cursor-not-allowed disabled:opacity-45',
        className
      )}
      ref={ref}
      {...props}
    />
  );
});
Input.displayName = 'Input';

export { Input };
