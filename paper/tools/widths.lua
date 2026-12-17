local function lens(s)
  local L = utf8.len(s) or #s
  local W = 0
  for w in s:gmatch("%S+") do local l = utf8.len(w) or #w; if l > W then W = l end end
  return L, W
end
function Table(tbl)
  local n = #tbl.colspecs
  local mx, mw = {}, {}
  for i=1,n do mx[i]=3; mw[i]=3 end
  local function scan(rows, ishead)
    for _,row in ipairs(rows) do
      for i,cell in ipairs(row.cells) do
        if i<=n then
          local L, W = lens(pandoc.utils.stringify(cell.contents))
          if not ishead and L > mx[i] then mx[i]=L end
          if W > mw[i] then mw[i]=W end
        end
      end
    end
  end
  scan(tbl.head.rows, true)
  for _,b in ipairs(tbl.bodies) do scan(b.body, false) end
  local want, tot = {}, 0
  for i=1,n do want[i]=math.max(mw[i], math.min(mx[i], 34)) + 1.5; tot=tot+want[i] end
  local cap = (n > 9) and 150 or 100
  local total_width = math.min(1.0, tot/cap)
  for i=1,n do tbl.colspecs[i][2] = total_width*want[i]/tot end
  if n > 9 then
    return {pandoc.RawBlock('latex','\\begin{landscape}'), tbl, pandoc.RawBlock('latex','\\end{landscape}')}
  end
  return tbl
end
