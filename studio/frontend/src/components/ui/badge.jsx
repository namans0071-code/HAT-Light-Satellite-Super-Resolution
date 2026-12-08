import * as React from 'react';
import { cva } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const badgeVariants = cva(
  'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10px] font-medium tracking-tight transition-colors',
  {
    variants: {
      variant: {
        default:
          'border-sky-400/35 bg-sky-400/12 text-sky-100 shadow-[inset_0_1px_0_rgba(186,230,253,0.16)]',
        solid:
          'border-sky-200/70 bg-gradient-to-br from-teal-300 to-sky-400 text-[#04131c] font-semibold',
        glass:
          'border-slate-300/20 bg-[#10151e]/95 text-slate-200 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]',
        outline:
          'border-slate-300/20 bg-[#0c1017] text-slate-300',
      },
    },
    defaultVariants: {
      variant: 'glass',
    },
  }
);

function Badge({ className, variant, ...props }) {
  return (
    <span className={cn(badgeVariants({ variant }), className)} {...props} />
  );
}

export { Badge, badgeVariants };
