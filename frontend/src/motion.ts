import { useLayoutEffect, useRef } from 'react';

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
      duration: Number.parseFloat(tokens.getPropertyValue('--motion-selection')),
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
  }, [section]);

  return { navigation, rail };
}
