-- Allow explicit local snapshot replacement inside a guarded transaction
CREATE OR REPLACE FUNCTION prevent_sealed_snapshot_mutation()
RETURNS TRIGGER AS $$
BEGIN
    IF OLD.status = 'sealed' THEN
        IF TG_OP = 'DELETE'
           AND current_setting('adquant.allow_snapshot_replace', true) = 'on' THEN
            RETURN OLD;
        END IF;
        RAISE EXCEPTION 'sealed snapshot % is immutable', OLD.snapshot_id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
