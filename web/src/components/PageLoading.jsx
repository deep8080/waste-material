export default function PageLoading() {
  return (
    <div className="page-loading" role="status" aria-live="polite">
      <div className="page-loading-inner">
        <span className="page-loading-spinner" aria-hidden="true" />
        <span>Loading…</span>
      </div>
    </div>
  );
}
