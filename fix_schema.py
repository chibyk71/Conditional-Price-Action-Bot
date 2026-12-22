path = 'src/cpab/storage/database.py'
with open(path, 'rb') as f:
    data = f.read().decode('utf-8')

start = data.find('CREATE TABLE IF NOT EXISTS signals')
end = data.find('CREATE TABLE IF NOT EXISTS observations')
assert start != -1 and end != -1

old_block = data[start:end]

new_block = '''CREATE TABLE IF NOT EXISTS signals (
    signal_id TEXT NOT NULL,
    setup_id TEXT NOT NULL,
    instance_id TEXT NOT NULL,
    config_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    candle_epoch INTEGER NOT NULL,
    generated_at REAL NOT NULL,
    created_at TEXT NOT NULL,
    serializer_version INTEGER NOT NULL DEFAULT 1,
    payload_json TEXT NOT NULL,
    identity_sha256 TEXT NOT NULL,
    PRIMARY KEY (signal_id),
    FOREIGN KEY (signal_id) REFERENCES observations(signal_id)
);

CREATE INDEX IF NOT EXISTS idx_signals_symbol_timeframe_candle_epoch
    ON signals(symbol, timeframe, candle_epoch);
CREATE INDEX IF NOT EXISTS idx_signals_setup_id_candle_epoch
    ON signals(setup_id, candle_epoch);
CREATE INDEX IF NOT EXISTS idx_signals_candle_epoch
    ON signals(candle_epoch);
CREATE INDEX IF NOT EXISTS idx_signals_generated_at
    ON signals(generated_at);
CREATE INDEX IF NOT EXISTS idx_signals_created_at
    ON signals(created_at);
'''

new_data = data.replace(old_block, new_block)

with open(path, 'w', newline='') as f:
    f.write(new_data)

print('replaced. old len', len(old_block), 'new len', len(new_block))
