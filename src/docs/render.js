import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';
import markdown from './documentation.md?raw';

const images = import.meta.glob('./*.png', { eager: true, import: 'default' });

/** Points ./name.png images at the bundled files next to documentation.md. */
function bundledImages() {
	const visit = (node) => {
		if (node.tagName === 'img') {
			const image = images[`./${String(node.properties.src || '').replace(/^\.?\//, '')}`];
			if (image) node.properties.src = image.src;
		}
		node.children?.forEach(visit);
	};
	return visit;
}

/** documentation.md as HTML, rendered on the server. */
export async function renderDocumentation() {
	const file = await unified()
		.use(remarkParse)
		.use(remarkMath)
		.use(remarkRehype)
		.use(rehypeKatex)
		.use(bundledImages)
		.use(rehypeStringify)
		.process(markdown);
	return String(file);
}
