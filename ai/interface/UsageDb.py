"""One autocommitted write on each side of inference. No open transaction during I/O."""
from datetime import timezone

from pymysql import MySQLError

from ai.interface.DbMgr import DbMgr


class UsageUnavailable(Exception):
    pass


class UsageDb:
    def __init__(self, settings):
        self.settings = settings

    def _run(self, statement, params=(), *, read=False):
        try:
            with DbMgr(**self.settings) as db:
                if read:
                    return db.query(statement, params)
                return db.execute(statement, params)
        except (MySQLError, OSError) as exc:
            raise UsageUnavailable() from exc

    def health(self):
        self._run("SELECT transaction_id FROM inference_attempt LIMIT 1", read=True)

    def begin(self, attempt):
        written = self._run("""INSERT INTO inference_attempt
            (application, transaction_id, started_at, model, prompt_bytes, status)
            VALUES (%(application)s, %(transaction_id)s, %(started_at)s,
                    %(model)s, %(prompt_bytes)s, 'pending')""", vars(attempt))
        if written != 1:
            raise UsageUnavailable()

    def finish(self, outcome):
        return self._run("""UPDATE inference_attempt SET
            finished_at=%(finished_at)s, status=%(status)s, error=%(error)s,
            effective_model=%(effective_model)s, provider_id=%(provider_id)s,
            response_bytes=%(response_bytes)s, duration_ms=%(duration_ms)s,
            first_text_ms=%(first_text_ms)s, input_tokens=%(input_tokens)s,
            cached_input_tokens=%(cached_input_tokens)s,
            cache_write_input_tokens=%(cache_write_input_tokens)s,
            output_tokens=%(output_tokens)s, reasoning_output_tokens=%(reasoning_output_tokens)s,
            total_tokens=%(total_tokens)s
            WHERE application=%(application)s AND transaction_id=%(transaction_id)s
              AND status='pending'""", outcome) == 1

    def usage(self, application, transaction_id=None):
        sql = """SELECT transaction_id, application, started_at, finished_at, status, error,
                 model, effective_model, provider_id, prompt_bytes, response_bytes, duration_ms,
                 first_text_ms, input_tokens, cached_input_tokens, cache_write_input_tokens,
                 output_tokens, reasoning_output_tokens, total_tokens
                 FROM inference_attempt WHERE application=%s"""
        params = (application,)
        if transaction_id:
            sql += " AND transaction_id=%s"
            params += (transaction_id,)
        rows = self._run(sql + " ORDER BY started_at DESC, transaction_id DESC LIMIT 100",
                         params, read=True)
        for row in rows:
            for key in ("started_at", "finished_at"):
                if row[key] is not None:
                    row[key] = row[key].replace(tzinfo=timezone.utc).isoformat()
        return rows
