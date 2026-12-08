import React from 'react';
import { BUTTON, SMALL_BUTTON } from './classes';

const Documentation = ({ isOpen, onClose, html }) => {
	// Don't render anything if not open
	if (!isOpen) return null;

	return (
		<div className="fixed inset-0 z-[1000] flex items-center justify-center bg-scrim/50" onClick={onClose}>
			<div
				className="relative flex max-h-[85vh] w-[90%] max-w-[1000px] flex-col overflow-y-auto bg-surface text-on-surface shadow-lg"
				role="dialog"
				aria-modal="true"
				aria-labelledby="resource-estimator-docs-title"
				onClick={e => e.stopPropagation()}
			>
				<div className="flex items-center justify-between gap-4 border-b border-border px-6 py-4">
					<h3 id="resource-estimator-docs-title" className="m-0 text-xl font-semibold">FiQCI Resource Estimator Documentation</h3>
					<button
						type="button"
						className={SMALL_BUTTON}
						onClick={onClose}
					>
						Close
					</button>
				</div>
				<div className="flex-1 overflow-y-auto px-6 pt-2 pb-6">
					<div className="prose max-w-none text-on-surface dark:prose-invert prose-headings:text-on-surface prose-a:text-fiqci-link prose-strong:text-on-surface prose-code:text-on-surface prose-code:before:content-none prose-code:after:content-none" dangerouslySetInnerHTML={{ __html: html }} />
				</div>
			</div>
		</div>
	);
};

export default Documentation;

// Documentation button component for reuse
export const DocumentationButton = ({ onClick }) => {
	return (
		<button
			type="button"
			onClick={onClick}
			className={BUTTON}
		>
			Documentation
		</button>
	);
};
