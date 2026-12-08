/**
 * Parts of the app that are built but not shown yet. Lab › Request trace reads the engine's per-request trace and
 * step details, which the console's backend does not forward yet; while this is false the tab, its route
 * (#/lab/trace opens Experiments) and Chat's "Trace this reply in Lab" stay hidden. Chat's "Show how it was
 * generated" needs only the chat reply's own trace fields and stays.
 */
export const REQUEST_TRACE = false;
