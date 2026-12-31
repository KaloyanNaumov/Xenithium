/** Copying for the whole console, from pages served over plain HTTP too. */

/** What copyText needs from the browser: the async clipboard, present only in a secure context (https or
 *  localhost), and a document to make a selection in where it is not. A test hands in its own script. */
export interface CopyHost {
  clipboard?: { writeText(text: string): Promise<void> } | undefined;
  document: Pick<Document, 'createElement' | 'execCommand'> & {
    body: Pick<Document['body'], 'appendChild' | 'removeChild'>;
  };
}

/**
 * The text onto the clipboard; false when the browser could not do it at all.
 * A console opened over the LAN on plain HTTP is not a secure context: the clipboard API is missing there, so the
 * copy falls back to a hidden read-only textarea, a selection and the legacy copy command - which HTTP pages still
 * have. The button then only ever needs its "failed" word for a browser that refused both.
 */
export async function copyText(text: string, host: CopyHost): Promise<boolean> {
  if (host.clipboard) {
    try {
      await host.clipboard.writeText(text);
      return true;
    } catch {
      // the browser refused (no permission): the selection route still may not need it
    }
  }
  const area = host.document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.position = 'fixed';
  area.style.left = '-200vw'; // off the page, but still selectable (display:none cannot be selected)
  host.document.body.appendChild(area);
  area.select();
  area.setSelectionRange(0, text.length);
  let ok: boolean;
  try {
    ok = host.document.execCommand('copy');
  } catch {
    ok = false; // a browser without the command throws rather than answering false
  }
  host.document.body.removeChild(area);
  return ok;
}
