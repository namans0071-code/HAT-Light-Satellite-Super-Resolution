import * as React from 'react';
import * as TabsPrimitive from '@radix-ui/react-tabs';
import { cn } from '@/lib/utils';

const Tabs = TabsPrimitive.Root;

const TabsList = React.forwardRef(({ className, ...props }, ref) => (
  <TabsPrimitive.List
    ref={ref}
    className={cn(
      'inline-flex items-center justify-center rounded-full border border-white/[0.11] bg-[#0b0b0d]/95 p-1 text-white/65 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]',
      className
    )}
    {...props}
  />
));
TabsList.displayName = TabsPrimitive.List.displayName;

const TabsTrigger = React.forwardRef(({ className, ...props }, ref) => (
  <TabsPrimitive.Trigger
    ref={ref}
    className={cn(
      'inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-full border border-transparent px-3.5 py-1.5 text-xs font-medium transition-all duration-200 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-white/35 disabled:pointer-events-none disabled:opacity-40 data-[state=active]:bg-gradient-to-b data-[state=active]:from-white/[0.12] data-[state=active]:to-white/[0.04] data-[state=active]:border-white/25 data-[state=active]:text-white data-[state=active]:font-semibold data-[state=active]:shadow-[inset_0_1px_0_rgba(255,255,255,0.24),0_4px_12px_-4px_rgba(0,0,0,0.65)] hover:text-white',
      className
    )}
    {...props}
  />
));
TabsTrigger.displayName = TabsPrimitive.Trigger.displayName;

const TabsContent = React.forwardRef(({ className, ...props }, ref) => (
  <TabsPrimitive.Content
    ref={ref}
    className={cn('mt-2 focus-visible:outline-none', className)}
    {...props}
  />
));
TabsContent.displayName = TabsPrimitive.Content.displayName;

export { Tabs, TabsList, TabsTrigger, TabsContent };
