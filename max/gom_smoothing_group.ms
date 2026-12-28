/*
	GOM SMOOTHING GROUP v1.0.0  (3ds Max 2013 trở lên)

	Gom các smoothing group thừa (hay gặp khi đem model từ Blender qua) về ít group nhất mà bóng nhìn y như cũ.

	Cách dùng: kéo file này thả vào khung nhìn của Max (hoặc Scripting > Run Script), chọn object rồi bấm Dọn.
		Auto        : dùng ít group nhất có thể.
		Tối đa N    : như Auto, nhưng nếu vẫn quá N thì cho các mặt lẻ (cạnh cứng cả vòng) về không có group,
		              nhìn vẫn y như cũ. Vẫn không xuống được N thì dừng ở mức thấp nhất và báo, KHÔNG ép làm sai bóng.
		Xem trước   : chỉ đếm, không sửa gì.
		Trả lại     : đưa smoothing group của lần dọn gần nhất về như cũ (dùng được tới khi tắt Max).

	Chỉ ghi smoothing group. Không đụng điểm, cạnh, mặt, UV, vật liệu, modifier, không tự lưu file.
	Trước khi ghi, script so lại từng cạnh cứng / mềm và từng điểm với bản cũ; lệch 1 chỗ là bỏ, không ghi.
	Chỉ làm với Editable Poly / Editable Mesh; object có modifier thì chỉ dọn lớp gốc bên dưới.
*/

global GomSG_Core, GomSG_History, GomSG_Dialog
try ( destroyDialog GomSG_Dialog ) catch ()
if GomSG_History == undefined do GomSG_History = #()

-- =====================================================================
-- Phần tính toán (không gọi lệnh nào của Max ngoài phép toán)
-- =====================================================================
struct GomSG_Core
(
	nf = 0,              -- số mặt
	nv = 0,              -- số điểm
	sg = #(),            -- smoothing group từng mặt (số 32 bit)
	fv = #(),            -- các điểm của từng mặt
	vf = #(),            -- các mặt quanh từng điểm
	pa = #(),            -- 2 mặt chung 1 cạnh: pa[i], pb[i]
	pb = #(),
	uf = #(),            -- vùng mềm liền nhau (union-find)
	multi = #(),         -- điểm có từ 2 bóng riêng trở lên: danh sách các nhóm mặt
	members = #(),       -- số mặt của từng vùng
	twisted = #(),       -- vùng có cạnh cứng nằm lọt bên trong: 1 group không đủ
	hasTwisted = false,
	lower = 1,           -- số group tối thiểu chắc chắn phải có
	np = 0,              -- số mảnh; mỗi mảnh mang đúng 1 group
	fp = #(),            -- các mảnh chứa từng mặt
	loose = #(),         -- mảnh là 1 mặt lẻ, cứng cả vòng
	adj = #(),           -- các mảnh không được trùng group với nhau
	paint = #(),         -- group của từng mảnh
	broken = false,
	result = #(),
	countBefore = 0,
	countAfter = 0,
	zeroed = 0,          -- số mặt lẻ được đưa về không có group

	fn bitCount m =
	(
		local total = 0
		for b = 1 to 32 do if (bit.get m b) do total += 1
		total
	),

	fn countGroups list =
	(
		local all = 0
		for m in list do all = bit.or all m
		bitCount all
	),

	fn lowestFree m =
	(
		local c = 1
		while (c <= 32) and (bit.get m c) do c += 1
		c
	),

	fn rootIn list x =
	(
		while list[x] != x do
		(
			list[x] = list[list[x]]
			x = list[x]
		)
		x
	),

	fn unite list a b =
	(
		local ra = rootIn list a
		local rb = rootIn list b
		if ra != rb do list[rb] = ra
	),

	-- Các mặt quanh 1 điểm chia thành từng nhóm cùng bóng: trùng ít nhất 1 group là cùng nhóm. Mặt không có group thì bỏ ra.
	fn shadesAt faces groups =
	(
		local masks = #()
		local lists = #()
		for f in faces do
		(
			local m = groups[f]
			if m != 0 do
			(
				local hit = 0
				for i = masks.count to 1 by -1 do
				(
					if (bit.and masks[i] m) != 0 do
					(
						if hit == 0 then append lists[i] f
						else
						(
							join lists[i] lists[hit]
							masks[i] = bit.or masks[i] masks[hit]
							deleteItem lists hit
							deleteItem masks hit
						)
						masks[i] = bit.or masks[i] m
						hit = i
					)
				)
				if hit == 0 do
				(
					append masks m
					append lists #(f)
				)
			)
		)
		lists
	),

	fn analyse =
	(
		vf = for v = 1 to nv collect #()
		local farEnd = for v = 1 to nv collect #()
		local farFace = for v = 1 to nv collect #()
		pa = #()
		pb = #()
		for f = 1 to nf do
		(
			local ring = fv[f]
			for i = 1 to ring.count do
			(
				local v = ring[i]
				local w = if i == ring.count then ring[1] else ring[i + 1]
				local around = vf[v]
				if (around.count == 0) or (around[around.count] != f) do append around f
				if v != w do
				(
					local lo = amin v w
					local hi = amax v w
					local ends = farEnd[lo]
					local owners = farFace[lo]
					if sg[f] != 0 do
					(
						for k = 1 to ends.count do
						(
							if (ends[k] == hi) and (owners[k] != f) do
							(
								append pa owners[k]
								append pb f
							)
						)
						append ends hi
						append owners f
					)
				)
			)
		)

		uf = for f = 1 to nf collect f
		multi = #()
		lower = 1
		for v = 1 to nv do
		(
			if vf[v].count > 1 do
			(
				local shades = shadesAt vf[v] sg
				for s in shades do for i = 2 to s.count do unite uf s[1] s[i]
				if shades.count > 1 do
				(
					append multi shades
					lower = amax lower shades.count
				)
			)
		)

		members = for f = 1 to nf collect 0
		twisted = for f = 1 to nf collect false
		hasTwisted = false
		for f = 1 to nf do if sg[f] != 0 do members[rootIn uf f] += 1
		for shades in multi do
		(
			local roots = #()
			for s in shades do
			(
				local r = rootIn uf s[1]
				if (findItem roots r) > 0 then
				(
					twisted[r] = true
					hasTwisted = true
				)
				else append roots r
			)
		)
		for i = 1 to pa.count do
		(
			if (bit.and sg[pa[i]] sg[pb[i]]) == 0 do
			(
				local r = rootIn uf pa[i]
				if r == (rootIn uf pb[i]) do
				(
					twisted[r] = true
					hasTwisted = true
				)
			)
		)
	),

	fn addPiece faces =
	(
		np += 1
		loose[np] = false
		for f in faces do append fp[f] np
	),

	-- Vùng có cạnh cứng bên trong, cách 1: phủ lại vùng bằng ít mảnh nhất tìm được
	fn growPieces =
	(
		local inside = for f = 1 to nf collect ((sg[f] != 0) and twisted[rootIn uf f])
		local la = #()
		local lb = #()
		local lnk = for f = 1 to nf collect #()      -- các mối nối mềm phải giữ
		local foe = for f = 1 to nf collect #()      -- các mặt không được trùng group
		for i = 1 to pa.count do
		(
			local a = pa[i]
			local b = pb[i]
			if inside[a] and inside[b] do
			(
				if (bit.and sg[a] sg[b]) != 0 then
				(
					append la a
					append lb b
					append lnk[a] la.count
					append lnk[b] la.count
				)
				else
				(
					if (rootIn uf a) == (rootIn uf b) do
					(
						append foe[a] b
						append foe[b] a
					)
				)
			)
		)
		for shades in multi do
		(
			for i = 1 to shades.count - 1 do
			(
				local r = rootIn uf shades[i][1]
				if twisted[r] do
				(
					for j = i + 1 to shades.count do
					(
						if (rootIn uf shades[j][1]) == r do
						(
							for a in shades[i] do for b in shades[j] do
							(
								append foe[a] b
								append foe[b] a
							)
						)
					)
				)
			)
		)
		-- mặt chỉ chạm nhau ở 1 điểm mà vẫn cùng bóng: thêm mối nối
		for v = 1 to nv do
		(
			if (vf[v].count > 1) and ((for f in vf[v] where inside[f] collect f).count > 1) do
			(
				for s in (shadesAt vf[v] sg) do
				(
					if inside[s[1]] and (s.count > 1) do
					(
						local lab = for i = 1 to s.count collect i
						for i = 1 to s.count do
						(
							for k in lnk[s[i]] do
							(
								local other = if la[k] == s[i] then lb[k] else la[k]
								local j = findItem s other
								if j > 0 do unite lab i j
							)
						)
						for i = 1 to s.count - 1 do for j = i + 1 to s.count do
						(
							if ((rootIn lab i) != (rootIn lab j)) and ((bit.and sg[s[i]] sg[s[j]]) != 0) do
							(
								append la s[i]
								append lb s[j]
								append lnk[s[i]] la.count
								append lnk[s[j]] la.count
								unite lab i j
							)
						)
					)
				)
			)
		)

		local done = for i = 1 to la.count collect false
		local mark = for f = 1 to nf collect 0
		local crew = for f = 1 to nf collect f
		local turn = 0
		for start = 1 to la.count do
		(
			if not done[start] do
			(
				turn += 1
				local taken = #()
				local calm = #(la[start], lb[start])     -- mặt không dính cạnh cứng: lấy trước
				local edgy = #()                         -- mặt sát cạnh cứng: đi liền mạch 1 bên
				local head = 1
				while (head <= calm.count) or (edgy.count > 0) do
				(
					local f = 0
					if head <= calm.count then
					(
						f = calm[head]
						head += 1
					)
					else
					(
						f = edgy[edgy.count]
						deleteItem edgy edgy.count
					)
					if mark[f] != turn do
					(
						local fits = true
						for h in foe[f] while fits do if mark[h] == turn do fits = false
						if fits do
						(
							mark[f] = turn
							append taken f
							-- chỉ lan qua mối nối chưa ai lo, nên các lượt sau chỉ đi quanh cạnh cứng
							for k in lnk[f] do
							(
								local other = if la[k] == f then lb[k] else la[k]
								if (not done[k]) and (mark[other] != turn) do
								(
									if foe[other].count == 0 then append calm other else append edgy other
								)
							)
						)
					)
				)
				-- chỉ giữ phần thật sự cần cho các mối nối chưa ai lo
				local need = #()
				for f in taken do
				(
					for k in lnk[f] do
					(
						if (not done[k]) and (mark[la[k]] == turn) and (mark[lb[k]] == turn) do
						(
							done[k] = true
							append need k
						)
					)
				)
				for k in need do
				(
					crew[la[k]] = la[k]
					crew[lb[k]] = lb[k]
				)
				for k in need do unite crew la[k] lb[k]
				local heads = #()
				local parts = #()
				local seen = #()
				for k in need do for f in #(la[k], lb[k]) do
				(
					if seen[f] != turn do
					(
						seen[f] = turn
						local r = rootIn crew f
						local spot = findItem heads r
						if spot == 0 do
						(
							append heads r
							append parts #()
							spot = heads.count
						)
						append parts[spot] f
					)
				)
				for part in parts do addPiece part
			)
		)
	),

	-- Vùng có cạnh cứng bên trong, cách 2: giữ nguyên các mảng group cũ, chỉ đánh số lại
	fn keepPieces =
	(
		local slot = #()
		local ids = #()
		local faceOf = #()
		for f = 1 to nf do
		(
			if (sg[f] != 0) and twisted[rootIn uf f] do
			(
				local row = #()
				for b = 1 to 32 do
				(
					if (bit.get sg[f] b) then
					(
						append ids (ids.count + 1)
						append faceOf f
						append row ids.count
					)
					else append row 0
				)
				slot[f] = row
			)
		)
		for v = 1 to nv do
		(
			local rows = for f in vf[v] where (slot[f] != undefined) collect slot[f]
			if rows.count > 1 do
			(
				for b = 1 to 32 do
				(
					local first = 0
					for row in rows do
					(
						if row[b] != 0 do
						(
							if first == 0 then first = row[b] else unite ids first row[b]
						)
					)
				)
			)
		)
		local parts = for i = 1 to ids.count collect #()
		for i = 1 to ids.count do append parts[rootIn ids i] faceOf[i]
		for part in parts do if part.count > 0 do addPiece part
	),

	fn makePieces way =
	(
		np = 0
		loose = #()
		fp = for f = 1 to nf collect #()
		local own = for f = 1 to nf collect 0
		for f = 1 to nf do
		(
			if sg[f] != 0 do
			(
				local r = rootIn uf f
				if not twisted[r] do
				(
					if own[r] == 0 do
					(
						np += 1
						own[r] = np
						loose[np] = (members[r] == 1)
					)
					append fp[f] own[r]
				)
			)
		)
		if hasTwisted do ( if way == 1 then growPieces() else keepPieces() )
	),

	fn forbid listA listB =
	(
		for p in listA do for q in listB do
		(
			if p == q then broken = true
			else
			(
				append adj[p] q
				append adj[q] p
			)
		)
	),

	fn linkPieces =
	(
		broken = false
		adj = for p = 1 to np collect #()
		for shades in multi do
		(
			local sets = #()
			for s in shades do
			(
				local pieces = #()
				for f in s do for p in fp[f] do appendIfUnique pieces p
				append sets pieces
			)
			for i = 1 to sets.count - 1 do for j = i + 1 to sets.count do forbid sets[i] sets[j]
		)
		if hasTwisted do
		(
			for i = 1 to pa.count do
			(
				local a = pa[i]
				local b = pb[i]
				if ((bit.and sg[a] sg[b]) == 0) and ((rootIn uf a) == (rootIn uf b)) do forbid fp[a] fp[b]
			)
		)
	),

	fn paintCount =
	(
		local k = 0
		for c in paint do if c > k do k = c
		k
	),

	-- Tô: mảnh nào còn ít lựa chọn nhất thì chọn group trước (DSATUR), rồi xáo thứ tự tô lại cho bớt group
	fn paintPieces skipLoose goal =
	(
		paint = for p = 1 to np collect 0
		local ban = for p = 1 to np collect 0
		local sat = for p = 1 to np collect 0
		local todo = for i = 1 to 33 collect #()
		local byDegree = for i = 1 to 40 collect #()
		local left = 0
		local work = 1
		for p = 1 to np do
		(
			if not (skipLoose and loose[p]) do
			(
				append byDegree[amin 40 (adj[p].count + 1)] p
				left += 1
				work += adj[p].count
			)
		)
		for list in byDegree do join todo[1] list
		local top = 1
		while left > 0 do
		(
			while (top > 1) and (todo[top].count == 0) do top -= 1
			local stack = todo[top]
			local p = stack[stack.count]
			deleteItem stack stack.count
			if (paint[p] == 0) and (sat[p] == top - 1) do
			(
				local c = lowestFree ban[p]
				paint[p] = c
				left -= 1
				if c <= 32 do
				(
					for q in adj[p] do
					(
						if (paint[q] == 0) and (not (skipLoose and loose[q])) and (not (bit.get ban[q] c)) do
						(
							ban[q] = bit.set ban[q] c true
							sat[q] += 1
							append todo[sat[q] + 1] q
							if (sat[q] + 1) > top do top = sat[q] + 1
						)
					)
				)
			)
		)

		local k = paintCount()
		local rounds = amin 40 (4000000 / work)
		local turn = 0
		while (turn < rounds) and (k > goal) and (k <= 32) do
		(
			turn += 1
			local lists = for i = 1 to k collect #()
			for p = 1 to np do if paint[p] > 0 do append lists[paint[p]] p
			local order = #()
			if (mod turn 3) == 0 then
			(
				-- group nhiều mảnh nhất tô trước
				local left2 = for i = 1 to k collect i
				while left2.count > 0 do
				(
					local big = 1
					for i = 2 to left2.count do if lists[left2[i]].count > lists[left2[big]].count do big = i
					append order left2[big]
					deleteItem left2 big
				)
			)
			else for i = k to 1 by -1 do append order i
			local fresh = for p = 1 to np collect 0
			for i in order do for p in lists[i] do
			(
				local m = 0
				for q in adj[p] do if fresh[q] > 0 do m = bit.set m fresh[q] true
				fresh[p] = lowestFree m
			)
			paint = fresh
			k = paintCount()
		)
		k
	),

	-- Mặt lẻ: còn chỗ trong giới hạn thì cho 1 group, hết chỗ thì để không có group (nhìn như nhau)
	fn paintLoose limit =
	(
		zeroed = 0
		for p = 1 to np do
		(
			if loose[p] do
			(
				local m = 0
				for q in adj[p] do if paint[q] > 0 do m = bit.set m paint[q] true
				local c = lowestFree m
				if c <= limit then paint[p] = c else zeroed += 1
			)
		)
	),

	fn buildGroups =
	(
		for f = 1 to nf collect
		(
			local m = 0
			for p in fp[f] do if paint[p] > 0 do m = bit.set m paint[p] true
			m
		)
	),

	-- So bản mới với bản cũ: từng cạnh cứng / mềm, từng điểm
	fn sameLook fresh =
	(
		local alike = (fresh.count == nf)
		for f = 1 to nf while alike do if (sg[f] == 0) and (fresh[f] != 0) do alike = false
		for i = 1 to pa.count while alike do
		(
			local a = pa[i]
			local b = pb[i]
			if ((bit.and sg[a] sg[b]) != 0) != ((bit.and fresh[a] fresh[b]) != 0) do alike = false
		)
		local tag = for f = 1 to nf collect 0
		for v = 1 to nv while alike do
		(
			if vf[v].count > 1 do
			(
				local old = shadesAt vf[v] sg
				local now = shadesAt vf[v] fresh
				for f in vf[v] do tag[f] = 0
				for i = 1 to now.count do for f in now[i] do tag[f] = i
				local used = #()
				for s in old while alike do
				(
					local t = tag[s[1]]
					if t == 0 then ( if s.count > 1 do alike = false )
					else
					(
						if not (appendIfUnique used t) do alike = false
						for f in s while alike do if tag[f] != t do alike = false
					)
				)
			)
		)
		alike
	),

	-- limit = 32 là Auto. Trả về true nếu tìm được bản gọn hơn (nằm trong result)
	fn solve limit =
	(
		result = sg
		countBefore = countGroups sg
		countAfter = countBefore
		local bestZero = 0
		if countBefore > 0 do
		(
			analyse()
			local ways = if hasTwisted then 2 else 1
			for way = 1 to ways do
			(
				if (way == 1) or (countAfter > lower) do
				(
					makePieces way
					linkPieces()
					if not broken do
					(
						zeroed = 0
						local k = paintPieces false lower
						if k > limit do
						(
							k = paintPieces true 1
							if k <= 32 do paintLoose (amax k limit)
						)
						if k <= 32 do
						(
							local fresh = buildGroups()
							local total = countGroups fresh
							if (total < countAfter) and (sameLook fresh) do
							(
								result = fresh
								countAfter = total
								bestZero = zeroed
							)
						)
					)
				)
			)
		)
		zeroed = bestZero
		countAfter < countBefore
	)
)

-- =====================================================================
-- Bảng điều khiển
-- =====================================================================
rollout GomSG_Dialog "Gom Smoothing Group 1.0.0" width:380 height:440
(
	radiobuttons rbMode "Số group sau khi dọn:" labels:#("Auto (ít nhất có thể)", "Tối đa") default:1 columns:2 align:#left
	spinner spMax "Tối đa: " type:#integer range:[1,32,7] fieldWidth:50 align:#left enabled:false
	button btPreview "Xem trước (không sửa)" width:170 height:28 align:#left across:2
	button btRun "Dọn object đang chọn" width:170 height:28 align:#right
	button btRestore "Trả lại lần dọn gần nhất" width:170 height:24 align:#left across:2
	button btCopy "Chép báo cáo" width:170 height:24 align:#right
	listbox lbReport "Kết quả:" height:16

	fn kindOf obj =
	(
		local c = classOf obj.baseObject
		if c == Editable_Poly then #poly else ( if c == Editable_mesh then #mesh else #none )
	)

	-- Lớp gốc để đọc / ghi. Editable Mesh mà Max không cho gọi thẳng lớp gốc thì gọi qua object
	fn sourceOf obj =
	(
		local base = obj.baseObject
		if (kindOf obj) == #mesh do ( try ( getNumFaces base ) catch ( base = obj ) )
		base
	)

	fn readGroups obj =
	(
		local base = sourceOf obj
		local groups = #()
		if (kindOf obj) == #poly then
		(
			for f = 1 to (polyop.getNumFaces base) do
			(
				local m = polyop.getFaceSmoothGroup base f
				append groups (if m == undefined then 0 else m)
			)
		)
		else
		(
			for f = 1 to (getNumFaces base) do append groups (getFaceSmoothGroup base f)
		)
		groups
	)

	fn readCore obj =
	(
		local base = sourceOf obj
		local core = GomSG_Core()
		core.sg = readGroups obj
		core.nf = core.sg.count
		local rings = #()
		if (kindOf obj) == #poly then
		(
			core.nv = polyop.getNumVerts base
			for f = 1 to core.nf do
			(
				local ring = polyop.getFaceVerts base f
				-- mặt đã xóa mà Max chưa dọn khỏi danh sách
				if ring == undefined then
				(
					core.sg[f] = 0
					append rings #()
				)
				else append rings ring
			)
		)
		else
		(
			core.nv = getNumVerts base
			for f = 1 to core.nf do
			(
				local tri = getFace base f
				append rings #(tri.x as integer, tri.y as integer, tri.z as integer)
			)
		)
		core.fv = rings
		core
	)

	-- Chỉ ghi những mặt có thay đổi, gom các mặt cùng giá trị ghi 1 lần
	fn writeGroups obj now fresh =
	(
		local base = sourceOf obj
		if (kindOf obj) == #poly then
		(
			local values = #()
			local sets = #()
			for f = 1 to fresh.count do
			(
				if fresh[f] != now[f] do
				(
					local k = findItem values fresh[f]
					if k == 0 do
					(
						append values fresh[f]
						append sets #()
						k = values.count
					)
					append sets[k] f
				)
			)
			for k = 1 to values.count do polyop.setFaceSmoothGroup base sets[k] values[k]
		)
		else
		(
			for f = 1 to fresh.count do if fresh[f] != now[f] do setFaceSmoothGroup base f fresh[f]
			update obj
		)
	)

	fn sameList a b =
	(
		local alike = (a.count == b.count)
		for i = 1 to a.count while alike do if a[i] != b[i] do alike = false
		alike
	)

	-- Trả về #(dòng báo cáo, đã sửa chưa, số group trước, số group sau)
	fn cleanOne obj limit doWrite saved =
	(
		local who = obj.name + ": "
		if (kindOf obj) == #none then #(who + "bỏ qua, chưa phải Editable Poly / Mesh", false, 0, 0)
		else
		(
			local core = readCore obj
			local better = core.solve limit
			local before = core.countBefore
			local after = core.countAfter
			local note = ""
			if after > limit do note += ", không xuống được " + (limit as string) + " nếu muốn giữ đúng bóng"
			if core.zeroed > 0 do note += ", " + (core.zeroed as string) + " mặt lẻ để trống group"
			if obj.modifiers.count > 0 do note += ", có modifier nên chỉ tính lớp gốc"
			if before == 0 then #(who + "không có smoothing group nào", false, 0, 0)
			else
			(
				if not better then #(who + "đã gọn sẵn, " + (before as string) + " group" + note, false, before, before)
				else
				(
					local story = who + (before as string) + " -> " + (after as string) + " group" + note
					if not doWrite then #(story, false, before, after)
					else
					(
						local old = core.sg
						local fresh = core.result
						local good = false
						local reason = "Max ghi không đúng như đã tính"
						try
						(
							writeGroups obj old fresh
							good = sameList (readGroups obj) fresh
						)
						catch ( reason = getCurrentException() )
						if good then
						(
							append saved #(obj, old, fresh)
							#(story, true, before, after)
						)
						else
						(
							writeGroups obj (readGroups obj) old
							local back = sameList (readGroups obj) old
							#(who + (if back then "LỖI, đã trả về như cũ: " else "LỖI, CHƯA TRẢ LẠI ĐƯỢC, đừng lưu file: ") + reason, false, before, before)
						)
					)
				)
			)
		)
	)

	fn setButtons state =
	(
		btPreview.enabled = state
		btRun.enabled = state
		btCopy.enabled = state
		btRestore.enabled = state and (GomSG_History.count > 0)
	)

	fn runAll doWrite =
	(
		local picked = getCurrentSelection()
		if picked.count == 0 then messageBox "Chưa chọn object nào." title:"Gom Smoothing Group"
		else
		(
			local limit = if rbMode.state == 1 then 32 else spMax.value
			local lines = #()
			local saved = #()
			local seen = #()
			local changed = 0
			local most = 0
			local mostBefore = 0
			setButtons false
			setWaitCursor()
			undo "Gom Smoothing Group" on
			(
				for obj in picked do
				(
					-- các bản instance dùng chung 1 mesh: chỉ làm 1 lần
					local id = getHandleByAnim obj.baseObject
					if appendIfUnique seen id do
					(
						local answer = #("", false, 0, 0)
						try ( answer = cleanOne obj limit doWrite saved )
						catch ( answer = #(obj.name + ": LỖI, không sửa gì: " + (getCurrentException()), false, 0, 0) )
						append lines answer[1]
						if answer[4] < answer[3] do changed += 1
						most = amax most answer[4]
						mostBefore = amax mostBefore answer[3]
					)
				)
			)
			if saved.count > 0 do append GomSG_History saved
			setArrowCursor()
			setButtons true
			redrawViews()
			lbReport.items = lines
			local msg = ""
			if changed == 0 then msg = "Không có gì để gom, xem chi tiết trong bảng."
			else
			(
				msg = (if doWrite then "Đã gom " else "Sẽ gom được ") + (changed as string) + " object.\n"
				msg += "Object nhiều group nhất: từ " + (mostBefore as string) + " còn " + (most as string) + " group."
			)
			messageBox msg title:"Gom Smoothing Group"
		)
	)

	fn restoreLast =
	(
		local saved = GomSG_History[GomSG_History.count]
		deleteItem GomSG_History GomSG_History.count
		local lines = #()
		undo "Trả lại Smoothing Group" on
		(
			for item in saved do
			(
				local obj = item[1]
				if not (isValidNode obj) then append lines "Bỏ qua 1 object đã bị xóa"
				else
				(
					local said = obj.name + ": đã trả lại như cũ"
					try
					(
						local now = readGroups obj
						if sameList now item[3] then
						(
							writeGroups obj now item[2]
							if not (sameList (readGroups obj) item[2]) do said = obj.name + ": LỖI, trả lại không đủ"
						)
						else said = obj.name + ": bỏ qua, đã bị sửa sau khi dọn"
					)
					catch ( said = obj.name + ": LỖI: " + (getCurrentException()) )
					append lines said
				)
			)
		)
		setButtons true
		redrawViews()
		lbReport.items = lines
	)

	on GomSG_Dialog open do setButtons true
	on rbMode changed state do spMax.enabled = (state == 2)
	on btPreview pressed do runAll false
	on btRun pressed do runAll true
	on btRestore pressed do if GomSG_History.count > 0 do restoreLast()
	on btCopy pressed do
	(
		local msg = "Gom Smoothing Group 1.0.0, 3ds Max " + ((maxVersion())[1] as string) + "\r\n"
		for said in lbReport.items do msg += said + "\r\n"
		setclipboardText msg
	)
)

createDialog GomSG_Dialog
