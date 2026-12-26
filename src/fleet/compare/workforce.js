// Inputs are simulated policy events. No headcount or employment shares enter
// the workload model. Positive differences mean less labor was required.
const policies=['fixed','condition','chains'];
const assumptions=[
 ['planned','Planned crew',1,0,50],
 ['repair','Repair crew',2,0,50],
 ['check','Person-min / inspection',5,0,1440],
 ['review','Person-min / AI request',15,0,1440],
 ['operator','Person-min / online hour',0,0,1440],
 ['weekly','Hours / week',40,1,168],
 ['weeks','Weeks / year',52,1,52],
 ['redeploy','Released time reused (%)',100,0,100],
 ['rate','Labor cost / hour (USD)',0,0,100000]
];
const defaults=Object.fromEntries(assumptions.map(([key,,value])=>[key,value]));
function workload(row,policy,a){
 const events=row[policy+'_activity'];
 const planned=events.planned*a.planned;
 const repair=events.repair*a.repair;
 const inspection=events.inspections*a.check/60;
 const review=policy==='chains'?row.requests*a.review/60:0;
 const operation=row[policy]*a.operator/60;
 return {planned,repair,inspection,review,operation,total:planned+repair+inspection+review+operation};
}
function laborImpact(row,a,base,hours){
 const fixed=workload(row,'fixed',a).total;
 const condition=workload(row,'condition',a).total;
 const chains=workload(row,'chains',a).total;
 const diff=(base==='fixed'?fixed:condition)-chains;
 const released=Math.max(0,diff), added=Math.max(0,-diff);
 const fteHours=a.weekly*a.weeks*hours/8760;
 const reused=released*(a.redeploy/100);
 return {fixedLabor:fixed,conditionLabor:condition,chainsLabor:chains,
   vsFixed:fixed-chains,vsCondition:condition-chains,saved:diff,
   released,added,reused,fte:diff/fteHours,unassigned:(released-reused)/fteHours,
   value:diff*a.rate};
}
