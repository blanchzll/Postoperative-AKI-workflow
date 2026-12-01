"""Predetermined source-code mapping. No model or outcome inputs."""
def classify_pcs(code):
 s=str(code).strip().upper()
 root=s[2] if len(s)>2 else None
 body=s[3] if len(s)>3 else None
 approach=s[4] if len(s)>4 else None
 organ="gastric" if body in {"4","6"} else "colorectal" if body in {"E","F","G","H","K","L","M","N","P"} else None
 eligible=len(s)>=5 and s[:2]=="0D" and root in {"B","T"} and organ is not None and approach in {"0","4"}
 return {"eligible":eligible,"organ":organ,"root":root,"approach":approach,"reason":"eligible_coded_excision_resection" if eligible else "not_target_procedure"}
