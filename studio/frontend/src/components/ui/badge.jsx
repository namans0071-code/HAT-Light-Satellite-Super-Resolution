import * as React from 'react';
import { cva } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const badgeVariants = cva(
  'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10px] font-medium tracking-tight transition-colors',
  {
    variants: {
      variant: {
        default:
          'border-white/30 bg-white/[0.15] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.3)]',
        solid:
          'border-white/80 bg-gradient-to-b from-white to-[#e2e2e8] text-[#070709] font-semibold',
        glass:
          'border-white/18 bg-white/[0.08] text-white/90 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.14)]',
        outline:
          'border-white/20 bg-white/[0.04] text-white/75',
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
