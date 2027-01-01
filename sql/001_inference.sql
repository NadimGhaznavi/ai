-- Run in the dedicated application catalog as the migration owner.
CREATE TABLE inference_attempt (
    transaction_id CHAR(36) PRIMARY KEY,
    application VARCHAR(40) NOT NULL,
    started_at DATETIME(6) NOT NULL,
    finished_at DATETIME(6),
    status ENUM('pending','succeeded','failed') NOT NULL,
    error VARCHAR(48),
    model VARCHAR(100) NOT NULL,
    effective_model VARCHAR(100),
    provider_id VARCHAR(200),
    prompt_bytes INT UNSIGNED NOT NULL,
    response_bytes INT UNSIGNED,
    duration_ms BIGINT UNSIGNED,
    first_text_ms BIGINT UNSIGNED,
    input_tokens BIGINT UNSIGNED,
    cached_input_tokens BIGINT UNSIGNED,
    cache_write_input_tokens BIGINT UNSIGNED,
    output_tokens BIGINT UNSIGNED,
    reasoning_output_tokens BIGINT UNSIGNED,
    total_tokens BIGINT UNSIGNED,
    INDEX by_app_time (application, started_at, transaction_id)
) ENGINE=InnoDB DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
