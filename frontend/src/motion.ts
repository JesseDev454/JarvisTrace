import { useLayoutEffect, useRef } from 'react';

// The optimized bundle may serialize time tokens in seconds.
function durationMs(value: string) {
  const token = value.trim();
  const duration = Number.parseFloat(token);
  return Number.isFinite(duration) ? duration * (token.endsWith('ms') ? 1 : 1000) : 0;
}

export function useNavigationRail(section: string) {
  const navigation = useRef<HTMLElement>(null);
  const rail = useRef<HTMLSpanElement>(null);
  const previous = useRef<HTMLAnchorElement | null>(null);

  useLayoutEffect(() => {
    const indicator = rail.current;
    const nav = navigation.current;
    const current = nav?.querySelector<HTMLAnchorElement>('a[aria-current="page"]') ?? null;
    const last = previous.current;
    previous.current = current;
    if (!nav || !indicator?.animate || !last?.isConnected || !current || last === current) return;

    const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
    if (preference.matches) return;

    const origin = last.getBoundingClientRect();
    const destination = current.getBoundingClientRect();
    const bounds = nav.getBoundingClientRect();
    if (!destination.width || origin.bottom !== destination.bottom) return;

    // The current link's static underline stays visible during the transfer.
    indicator.style.left = `${destination.left - bounds.left}px`;
    indicator.style.bottom = `${bounds.bottom - destination.bottom}px`;
    indicator.style.width = `${destination.width}px`;
    const tokens = getComputedStyle(indicator);
    const animation = indicator.animate([
      { transform: `translateX(${origin.left - destination.left}px) scaleX(${origin.width / destination.width})`, opacity: 0.75 },
      { transform: 'none', opacity: 1, offset: 0.75 },
      { transform: 'none', opacity: 0 },
    ], {
      duration: durationMs(tokens.getPropertyValue('--motion-selection')),
      easing: tokens.getPropertyValue('--motion-ease').trim(),
    });

    // A transparent indicator still contributes its old desktop width after rotation.
    const clearBounds = () => {
      indicator.style.removeProperty('left');
      indicator.style.removeProperty('bottom');
      indicator.style.removeProperty('width');
    };
    animation.onfinish = clearBounds;
    const cancel = () => {
      animation.onfinish = null;
      animation.cancel();
      clearBounds();
    };
    preference.addEventListener('change', cancel);
    window.addEventListener('resize', cancel);
    return () => {
      cancel();
      preference.removeEventListener('change', cancel);
      window.removeEventListener('resize', cancel);
    };
  }, [section]);

  return { navigation, rail };
}

export function useCameraLabelArrival(origin: { left: number; top: number } | undefined, ready: boolean, focus = true) {
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => {
    const label = heading.current;
    if (!label) return;
    if (focus) {
      window.scrollTo({ top: 0, behavior: 'instant' });
      label.focus({ preventScroll: true });
    }
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
    if (!origin || preference.matches || !label.animate) return;
    const target = label.getBoundingClientRect();
    const dx = Math.max(-12, Math.min(12, origin.left - target.left));
    const dy = Math.max(-8, Math.min(8, origin.top - target.top));
    const tokens = getComputedStyle(label);
    const animation = label.animate([
      { transform: `translate(${dx}px, ${dy}px)` },
      { transform: 'none' },
    ], {
      duration: durationMs(tokens.getPropertyValue('--motion-panel')),
      easing: tokens.getPropertyValue('--motion-ease').trim(),
    });
    const cancel = () => animation.cancel();
    preference.addEventListener('change', cancel);
    window.addEventListener('resize', cancel);
    return () => {
      cancel();
      preference.removeEventListener('change', cancel);
      window.removeEventListener('resize', cancel);
    };
  }, [origin, ready, focus]);
  return heading;
}
