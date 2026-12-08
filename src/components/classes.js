/*
 * Tailwind classes used in several components, as complete literals so that
 * the host's Tailwind finds them when it scans this package.
 */
const BUTTON_BASE = 'inline-flex cursor-pointer items-center justify-center gap-1.5 border font-medium disabled:cursor-default disabled:opacity-45';
const PLAIN = 'border-border bg-surface text-on-surface hover:bg-surface-muted';
const PRIMARY = 'border-primary bg-primary text-on-primary hover:border-primary-hover hover:bg-primary-hover';

export const BUTTON = `${BUTTON_BASE} px-3 py-1.5 ${PLAIN}`;
export const BUTTON_PRIMARY = `${BUTTON_BASE} px-5 py-2 text-base ${PRIMARY}`;
export const BUTTON_SUCCESS = `${BUTTON_BASE} px-5 py-2 text-base border-success bg-success text-on-success hover:border-success-hover hover:bg-success-hover`;
export const SMALL_BUTTON = `${BUTTON_BASE} px-2.5 py-1 text-sm ${PLAIN}`;
export const SMALL_BUTTON_PRIMARY = `${BUTTON_BASE} px-2.5 py-1 text-sm ${PRIMARY}`;
export const SMALL_BUTTON_DANGER = `${BUTTON_BASE} px-2.5 py-1 text-sm border-border bg-surface text-on-surface-error hover:bg-error-subtle`;

export const PANEL = 'border border-border bg-surface p-4';
export const PANEL_TITLE = 'm-0 text-lg font-semibold text-on-surface';
export const ITEM = 'border-b border-border py-3 last:border-b-0';
export const ITEM_TITLE = 'm-0 text-base font-medium';
export const CHIPS = 'my-1.5 flex flex-wrap gap-1.5';
export const CHIP = 'bg-surface-muted px-1.5 py-0.5 text-xs text-on-surface';
export const CHIP_DEVICE = 'bg-primary-subtle px-1.5 py-0.5 text-xs text-on-primary-subtle';
export const HIGHLIGHT = 'bg-primary-subtle text-on-primary-subtle';
export const EMPTY = 'my-2 text-on-surface-muted';
