-- TechCorp India HR Database Dump
-- Generated: 2025-11-15 | Version: PostgreSQL 15.4
-- Tables: employees, departments, salaries, attendance, performance_reviews

-- ─────────────────────────────────────────────────
-- TABLE: departments
-- ─────────────────────────────────────────────────
CREATE TABLE departments (
    dept_id         SERIAL PRIMARY KEY,
    name            VARCHAR(100) NOT NULL,
    head_count      INTEGER DEFAULT 0,
    attrition_pct   DECIMAL(5,2),
    avg_salary_inr  INTEGER,
    manager_name    VARCHAR(100),
    location        VARCHAR(50),
    created_at      TIMESTAMP DEFAULT NOW()
);

INSERT INTO departments (name, head_count, attrition_pct, avg_salary_inr, manager_name, location) VALUES
('Sales',   420, 22.10, 58000, 'Vikash Kumar',  'Hyderabad'),
('R&D',     680, 11.40, 82000, 'Sanjay Iyer',   'Hyderabad'),
('HR',      120, 14.80, 61000, 'Deepa Nair',    'Hyderabad'),
('Support', 250, 18.60, 52000, 'Meena Pillai',  'Hyderabad');

-- ─────────────────────────────────────────────────
-- TABLE: employees
-- ─────────────────────────────────────────────────
CREATE TABLE employees (
    employee_id      VARCHAR(10) PRIMARY KEY,
    full_name        VARCHAR(100) NOT NULL,
    dept_id          INTEGER REFERENCES departments(dept_id),
    job_role         VARCHAR(100),
    monthly_income   INTEGER,
    age              INTEGER,
    gender           CHAR(1),
    marital_status   VARCHAR(10),
    overtime         BOOLEAN DEFAULT FALSE,
    job_satisfaction INTEGER CHECK (job_satisfaction BETWEEN 1 AND 5),
    years_at_company INTEGER,
    attrition        BOOLEAN DEFAULT FALSE,
    hire_date        DATE,
    CONSTRAINT positive_income CHECK (monthly_income > 0)
);

INSERT INTO employees VALUES
('E001','Priya Kumar',1,'Sales Executive',58000,26,'F','Single',TRUE,2,2,TRUE,'2023-03-15'),
('E002','Arun Sharma',2,'Research Scientist',91000,34,'M','Married',FALSE,4,6,FALSE,'2019-06-01'),
('E003','Deepa Nair',3,'HR Manager',72000,38,'F','Married',FALSE,3,9,FALSE,'2016-02-20'),
('E004','Vikram Reddy',1,'Sales Executive',55000,24,'M','Single',TRUE,1,1,TRUE,'2024-08-10'),
('E005','Meena Pillai',4,'Support Analyst',48000,29,'F','Married',TRUE,2,3,FALSE,'2022-05-12'),
('E006','Sanjay Iyer',2,'Manufacturing Director',105000,45,'M','Married',FALSE,5,12,FALSE,'2013-01-08');

-- ─────────────────────────────────────────────────
-- TABLE: performance_reviews
-- ─────────────────────────────────────────────────
CREATE TABLE performance_reviews (
    review_id        SERIAL PRIMARY KEY,
    employee_id      VARCHAR(10) REFERENCES employees(employee_id),
    review_year      INTEGER,
    rating           INTEGER CHECK (rating BETWEEN 1 AND 5),
    salary_hike_pct  DECIMAL(4,1),
    bonus_multiplier DECIMAL(3,1),
    reviewer_id      VARCHAR(10),
    review_date      DATE
);

INSERT INTO performance_reviews (employee_id, review_year, rating, salary_hike_pct, bonus_multiplier, reviewer_id, review_date) VALUES
('E001', 2024, 2, 6.0, 0.5, 'E010', '2024-12-15'),
('E002', 2024, 4, 15.0, 1.5, 'E006', '2024-12-10'),
('E003', 2024, 3, 11.0, 1.0, 'E010', '2024-12-12'),
('E004', 2024, 1, 0.0,  0.0, 'E010', '2024-12-15'),
('E005', 2024, 3, 10.0, 1.0, 'E003', '2024-12-11');

-- ─────────────────────────────────────────────────
-- VIEWS
-- ─────────────────────────────────────────────────
CREATE OR REPLACE VIEW at_risk_employees AS
SELECT e.employee_id, e.full_name, d.name AS department,
       e.job_role, e.monthly_income, e.job_satisfaction,
       e.years_at_company, e.overtime,
       CASE
         WHEN e.overtime = TRUE AND e.job_satisfaction <= 2 THEN 'HIGH'
         WHEN e.overtime = TRUE OR e.job_satisfaction <= 2 THEN 'MEDIUM'
         ELSE 'LOW'
       END AS attrition_risk
FROM employees e
JOIN departments d ON e.dept_id = d.dept_id
WHERE e.attrition = FALSE
ORDER BY attrition_risk DESC;

-- Overall attrition rate
SELECT ROUND(100.0 * SUM(CASE WHEN attrition THEN 1 ELSE 0 END) / COUNT(*), 2)
  AS overall_attrition_pct
FROM employees;
