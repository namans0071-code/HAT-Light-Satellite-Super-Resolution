import * as React from 'react';
import { Slot } from '@radix-ui/react-slot';
import { cva } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-xl text-xs font-medium transition-all duration-200 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-white/40 disabled:pointer-events-none disabled:opacity-45 [&_svg]:pointer-events-none [&_svg]:shrink-0 active:scale-[0.98]',
  {
    variants: {
      variant: {
        default: 'liquid-cta font-semibold',
        glass: 'liquid-pill text-white hover:brightness-110',
        outline:
          'border border-white/14 bg-[#0f0f12] text-white/85 hover:bg-[#17171b] hover:text-white hover:border-white/28 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]',
        secondary:
          'bg-[#131317] text-white border border-white/14 hover:bg-[#1b1b20] hover:border-white/25 shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]',
        ghost: 'text-white/75 hover:bg-white/[0.07] hover:text-white',
      },
      size: {
        default: 'h-9 px-4 py-2',
        sm: 'h-8 rounded-lg px-3 text-[11px]',
        lg: 'h-10 rounded-xl px-5 text-xs',
        icon: 'h-8 w-8 rounded-lg',
      },
    },
    defaultVariants: {
      variant: 'default',
      size: 'default',
    },
  }
);

const Button = React.forwardRef(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : 'button';
    return (
      <Comp
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    );
  }
);
Button.displayName = 'Button';

export { Button, buttonVariants };
