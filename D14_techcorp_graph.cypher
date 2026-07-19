// TechCorp India Knowledge Graph — Sample Queries
// Day 14 · Agentic AI Engineering

CREATE (:Department {id:'D-001', name:'Research & Development', head_count:142, avg_attrition:0.12});
CREATE (:Department {id:'D-002', name:'Sales', head_count:89, avg_attrition:0.22});
CREATE (:Department {id:'D-003', name:'Human Resources', head_count:24, avg_attrition:0.09});
CREATE (:Department {id:'D-004', name:'Customer Support', head_count:67, avg_attrition:0.18});
CREATE (:Employee {id:'E-001', name:'Priya Nair', role:'Research Director', salary:185000, tenure:6, attrition:'No'});
CREATE (:Employee {id:'E-002', name:'Arjun Sharma', role:'Research Scientist', salary:95000, tenure:3, attrition:'No'});
CREATE (:Employee {id:'E-003', name:'Kavya Reddy', role:'Lab Technician', salary:62000, tenure:1, attrition:'Yes'});
CREATE (:Employee {id:'E-004', name:'Vikram Pillai', role:'Sales Manager', salary:120000, tenure:4, attrition:'No'});
CREATE (:Employee {id:'E-005', name:'Meena Iyer', role:'Sales Executive', salary:58000, tenure:2, attrition:'Yes'});
CREATE (:Employee {id:'E-006', name:'Deepak Rao', role:'Sales Executive', salary:56000, tenure:1, attrition:'Yes'});

// --- Sample Queries ---

// Q1: All employees in R&D
MATCH (e:Employee)-[:BELONGS_TO]->(d:Department {name:'Research & Development'})
RETURN e.name, e.role, e.salary;

// Q2: Who does Arjun Sharma report to?
MATCH (e:Employee {name:'Arjun Sharma'})-[:REPORTS_TO]->(mgr:Employee)
RETURN mgr.name AS manager, mgr.role;

// Q3: Direct reports of Priya Nair
MATCH (mgr:Employee {name:'Priya Nair'})<-[:REPORTS_TO]-(rep:Employee)
RETURN rep.name, rep.role;

// Q4: Employees who left (attrition) with their manager
MATCH (e:Employee {attrition:'Yes'})-[:REPORTS_TO]->(mgr:Employee)
RETURN e.name AS left_employee, e.dept_id, mgr.name AS manager;

// Q5: Critical open tickets and who raised them
MATCH (e:Employee)-[:RAISED]->(t:Ticket {priority:'Critical', status:'Open'})
RETURN e.name, t.id, t.type;

// Q6: Multi-hop — employee → manager → department → policy
MATCH (e:Employee {name:'Meena Iyer'})-[:REPORTS_TO]->(mgr)-[:BELONGS_TO]->(d:Department)-[:GOVERNED_BY]->(p:Policy)
RETURN e.name, mgr.name, d.name, p.title;

// Q7: Average salary per department (aggregation)
MATCH (e:Employee)-[:BELONGS_TO]->(d:Department)
RETURN d.name, count(e) AS headcount, avg(e.salary) AS avg_salary
ORDER BY avg_salary DESC;

// Q8: All managers (employees who have direct reports)
MATCH (mgr:Employee)<-[:REPORTS_TO]-(rep:Employee)
RETURN DISTINCT mgr.name AS manager, count(rep) AS direct_reports;

// Q9: Employees and all tickets they raised
MATCH (e:Employee)-[:RAISED]->(t:Ticket)
RETURN e.name, collect(t.id) AS tickets, count(t) AS ticket_count;

// Q10: Ticket resolution — employee who resolved each ticket
MATCH (t:Ticket {status:'Closed'})-[:RESOLVED_BY]->(e:Employee)
RETURN t.id, t.type, t.priority, t.resolution_hrs, e.name AS resolved_by;