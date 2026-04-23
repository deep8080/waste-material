import { Component } from "react";

/**
 * Catches render errors in child routes; avoids a blank screen in production builds.
 */
export class ErrorBoundary extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error("[ErrorBoundary]", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="empty-state error-boundary-fallback">
          <div className="empty-icon" aria-hidden="true">
            ⚠️
          </div>
          <h2>Something went wrong</h2>
          <p>{String(this.state.error.message)}</p>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => this.setState({ error: null })}
          >
            Try again
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
