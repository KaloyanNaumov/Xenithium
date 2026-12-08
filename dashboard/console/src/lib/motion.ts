/**
 * The console's transitions. Short and eased out, and none of them under prefers-reduced-motion.
 * The same times are in design/base.css, for what CSS alone can animate.
 */
import { cubicOut } from 'svelte/easing';
import { prefersReducedMotion } from 'svelte/motion';
import type { TransitionConfig } from 'svelte/transition';

export const BASE = 180;
export const SLOW = 260;

const time = (ms: number): number => (prefersReducedMotion.current ? 0 : ms);

/** Comes up into place: messages, menus, buttons that appear. */
export function rise(
  _node: Element,
  {
    y = 8,
    x = 0,
    duration = BASE,
    delay = 0,
  }: { y?: number; x?: number; duration?: number; delay?: number } = {},
): TransitionConfig {
  return {
    duration: time(duration),
    delay: time(delay),
    easing: cubicOut,
    css: (t, u) => `opacity: ${t}; transform: translate(${u * x}px, ${u * y}px)`,
  };
}

/** A dialog grows in, a drawer slides in from its side. --shade fades the backdrop with it. */
export function modal(_node: Element, { side }: { side: 'left' | 'right' | null }): TransitionConfig {
  return {
    duration: time(side ? SLOW : BASE),
    easing: cubicOut,
    css: (t, u) =>
      side
        ? `--shade: ${t}; transform: translateX(${(side === 'left' ? -u : u) * 100}%)`
        : `--shade: ${t}; opacity: ${t}; transform: translateY(${u * 12}px) scale(${1 - u * 0.03})`,
  };
}

/** Opens and closes its own height, and the gap its parent puts under it, so nothing below jumps. */
export function expand(node: HTMLElement, { duration = BASE }: { duration?: number } = {}): TransitionConfig {
  const style = getComputedStyle(node);
  const parent = node.parentElement ? getComputedStyle(node.parentElement) : null;
  const gap =
    parent?.display.includes('flex') && parent.flexDirection.startsWith('column')
      ? parseFloat(parent.rowGap) || 0
      : 0;
  const height = node.offsetHeight;
  const top = parseFloat(style.paddingTop) || 0;
  const bottom = parseFloat(style.paddingBottom) || 0;
  return {
    duration: time(duration),
    easing: cubicOut,
    css: (t, u) =>
      `overflow: hidden; min-height: 0; box-sizing: border-box; opacity: ${t}; height: ${t * height}px;` +
      `padding-top: ${t * top}px; padding-bottom: ${t * bottom}px; margin-bottom: ${-u * gap}px`,
  };
}

/** For animate:flip: how long rows take to their new place. */
export function moving(): { duration: number } {
  return { duration: time(BASE) };
}

/** For scrollTo: smooth, unless the person asked for less motion. */
export function scrollBehavior(): ScrollBehavior {
  return prefersReducedMotion.current ? 'instant' : 'smooth';
}
