/** The current route, reactive. */
import { href, parseHash, type Route, type Screen } from './route.ts';

export class Router {
  route = $state.raw<Route>(parseHash(location.hash));

  onHashChange = (): void => {
    this.route = parseHash(location.hash);
  };

  /** Changes the address without a new history entry: which day is open, not which page. */
  replace(screen: Screen, arg?: string | null, query?: Record<string, string>): void {
    history.replaceState(null, '', href(screen, arg, query));
    this.onHashChange();
  }

  go(screen: Screen, arg?: string | null, query?: Record<string, string>): void {
    location.hash = href(screen, arg, query);
  }
}
