CREATE TABLE IF NOT EXISTS admission_scores (
  admission_id VARCHAR(40) PRIMARY KEY,
  patient_id INT,
  age INT,
  gender CHAR(1),
  chronic_conditions INT,
  previous_stays_12m INT,
  emergency INT,
  length_of_stay INT,
  nb_medications INT,
  risk_score DOUBLE,
  high_risk TINYINT,
  model_version INT,
  scored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
