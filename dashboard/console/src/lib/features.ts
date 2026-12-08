/**
 * Parts of the app that are built but not shown yet. Lab › Request trace reads the engine's per-request trace and
 * step details, which the console's backend does not forward yet; while this is false the tab, its route
 * (#/lab/trace opens Experiments) and Chat's "Trace this reply in Lab" stay hidden. Chat's "Show how it was
 * generated" needs only the chat reply's own trace fields and stays.
 */
export const REQUEST_TRACE = false;

/**
 * The Lab screen. While this is false its menu entry and its number key are gone; the screen, its backend and its
 * address (#/lab) are untouched, so turning this on needs no other change.
 */
export const LAB = false;

/**
 * The Keys screen (sign-in, API keys, admin token). While this is false its menu entry, Console settings' link to it
 * and Chat's drawer link are gone; the screen and its address (#/keys) are untouched. Its sign-in text still names
 * the Keys screen, which a token-protected console reaches only once this is true.
 */
export const KEYS = false;
