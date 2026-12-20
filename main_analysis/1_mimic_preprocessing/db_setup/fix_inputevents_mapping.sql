-- Fix the column mapping of inputevents
-- The local import lacked caregiver_id, so all later columns were shifted by one
-- Rebuilds the inputevents view so that the official concept SQL runs

-- Drop the old view
DROP VIEW IF EXISTS mimiciv_icu.inputevents CASCADE;

-- View with the corrected mapping
CREATE VIEW mimiciv_icu.inputevents AS
SELECT
    subject_id::INT AS subject_id,
    hadm_id::INT AS hadm_id,
    stay_id::INT AS stay_id,
    NULL::INT AS caregiver_id,  -- missing in the import
    endtime::TIMESTAMP AS starttime,  -- stored starttime holds itemid
    storetime::TIMESTAMP AS endtime,   -- stored endtime holds starttime
    itemid::TIMESTAMP AS storetime,    -- stored storetime holds endtime
    amount::INT AS itemid,              -- stored itemid holds storetime; amount holds itemid
    CASE WHEN amountuom ~ '^[0-9\.-]+$' THEN amountuom::DOUBLE PRECISION ELSE NULL END AS amount,  -- amountuom holds amount
    rate AS amountuom,                  -- rate holds amountuom
    CASE WHEN rateuom ~ '^[0-9\.-]+$' THEN rateuom::DOUBLE PRECISION ELSE NULL END AS rate,  -- rateuom holds rate
    orderid AS rateuom,                 -- orderid holds rateuom
    linkorderid::BIGINT AS orderid,
    ordercategoryname::BIGINT AS linkorderid,
    secondaryordercategoryname AS ordercategoryname,
    ordercomponenttypedescription AS secondaryordercategoryname,
    ordercategorydescription AS ordercomponenttypedescription,
    patientweight AS ordercategorydescription,
    CASE WHEN totalamount ~ '^[0-9\.-]+$' THEN totalamount::DOUBLE PRECISION ELSE NULL END AS patientweight,
    CASE WHEN totalamountuom ~ '^[0-9\.-]+$' THEN totalamountuom::DOUBLE PRECISION ELSE NULL END AS totalamount,
    isopenbag AS totalamountuom,
    continueinnextdept::SMALLINT AS isopenbag,
    cancelreason::SMALLINT AS continueinnextdept,
    statusdescription AS cancelreason,
    CASE WHEN originalamount ~ '^[0-9\.-]+$' THEN originalamount::DOUBLE PRECISION ELSE NULL END AS statusdescription,
    CASE WHEN originalrate ~ '^[0-9\.-]+$' THEN originalrate::DOUBLE PRECISION ELSE NULL END AS originalamount,
    starttime::DOUBLE PRECISION AS originalrate  -- starttime holds a number (itemid)
FROM mimic_icu.inputevents;
