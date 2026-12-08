import * as React from 'react';
import { cva } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const badgeVariants = cva(
  'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10px] font-medium tracking-tight transition-colors',
  {
    variants: {
      variant: {
        default:
          'border-white/22 bg-white/[0.08] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.14)]',
        solid:
          'border-white/80 bg-gradient-to-b from-white to-[#e2e2e8] text-[#050506] font-semibold',
        glass:
          'border-white/14 bg-[#0f0f12]/90 text-white/90 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]',
        outline:
          'border-white/14 bg-[#0c0c0e] text-white/75',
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
